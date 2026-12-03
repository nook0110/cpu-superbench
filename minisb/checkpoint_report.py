import csv
import json
from pathlib import Path
from statistics import median

from scipy.stats import binomtest

from minisb import selector
from minisb.checkpoint import active_rows, confirmation, decisions, digest, fit, save


def table(path, rows, fields=None):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields if fields is not None else rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def fraction(k, n):
    if not n:
        return {"k": k, "n": n, "fraction": None, "ci95": None}
    ci = binomtest(k, n).proportion_ci(confidence_level=0.95)
    return {"k": k, "n": n, "fraction": k / n, "ci95": [ci.low, ci.high]}


def report(out: Path):
    config = json.loads((out / "config.json").read_text())
    model = json.loads((out / "model.json").read_text())
    journal = [json.loads(line) for line in (out / "raw.jsonl").read_text().splitlines()]
    rows = active_rows(journal)
    training = [r for r in rows if r["stage"] != "evaluation"]
    if json.loads(json.dumps(fit(training, config))) != model:
        raise ValueError("the saved model differs from a fit on the reference and training episodes")
    ev = [r for r in rows if r["stage"] == "evaluation"]
    expected = {(arm, b, fault) for arm in ("full", "selected") for b in range(config["evaluation_pairs"])
                for fault in ("none", config["fault"])}
    if {(r["arm"], r["block"], r["fault"]) for r in ev} != expected or len(ev) != len(expected):
        raise ValueError("incomplete or duplicated evaluation schedule")
    effects = {arm: confirmation([r for r in ev if r["arm"] == arm], config) for arm in ("full", "selected")}
    detail, per_probe, metrics, alarms = [], [], {}, {}
    for variant, arm, names in [("full", "full", config["probes"]),
                                ("projected", "full", model["subset"]),
                                ("selected", "selected", model["subset"])]:
        arm_rows = [r for r in ev if r["arm"] == arm]
        confirmed = set(effects[arm]["confirmed"])
        positives, negatives, invalid_negative, invalid_positive = set(), set(), set(), set()
        for r in arm_rows:
            block, healthy = r["block"], r["fault"] == "none"
            usable = r["check"]["status"] == "ok" and r["installed"]
            scores = decisions(r["check"]["results"], model) if usable else {}
            if usable and (scores != r["decisions"] or any(v["defective"] for v in scores.values()) != r["alarm"]):
                raise ValueError("online decisions differ from replay")
            triggered = [n for n in names if n in scores and scores[n]["defective"]]
            if not usable:
                (invalid_negative if healthy else invalid_positive).add(block)
            if triggered:
                (negatives if healthy else positives).add(block)
            ratio = None if healthy else effects[arm]["ratios"].get(block)
            detail.append({"variant": variant, "block": block + 1, "fault": r["fault"], "installed": r["installed"],
                           "witness_ratio": ratio, "effect_confirmed": (block in confirmed) if not healthy else "",
                           "check_status": r["check"]["status"], "triggers": ",".join(triggered),
                           "alarm": bool(triggered) if usable else "", "wall_s": r["wall_s"] if variant != "projected" else ""})
            for v in r["check"].get("results", []):
                if v["probe"] in names:
                    score = scores.get(v["probe"], {})
                    per_probe.append({"variant": variant, "block": block + 1, "fault": r["fault"], "probe": v["probe"],
                                      "median": median(v["samples"]), "unit": v["unit"], "similarity": score.get("similarity"),
                                      "threshold": model["alpha"][v["probe"]], "defective": score.get("defective"),
                                      "cost_s": v["cost_seconds"]})
        alarms[variant] = positives
        metrics[variant] = {
            "installed_faults": sum(r["installed"] for r in arm_rows if r["fault"] != "none"),
            "confirmed": len(confirmed), "confirmed_recall": fraction(len(positives & confirmed), len(confirmed)),
            "all_attempted_faults_alarm": fraction(len(positives), config["evaluation_pairs"]),
            "normal_fpr_completed": fraction(len(negatives), config["evaluation_pairs"] - len(invalid_negative)),
            "normal_alarm_fraction_bounds": [len(negatives) / config["evaluation_pairs"],
                                            len(negatives | invalid_negative) / config["evaluation_pairs"]],
            "incomplete_normals": sorted(invalid_negative), "incomplete_faults": sorted(invalid_positive),
            "predicted_healthy_probe_s": sum(model["healthy_cost_s"][n] for n in names)}
        if variant != "projected":
            metrics[variant]["timing"] = {
                fault: {key: median(r[key] for r in arm_rows if r["fault"] == fault) for key in ("wall_s", "instrumented_s")}
                for fault in ("none", config["fault"])}
    common = set(effects["full"]["confirmed"])
    full_hits = common & alarms["full"]
    rel = selector.coverage(["subset"], {"full": full_hits, "subset": common & alarms["projected"]})
    joint_detected = full_hits & set(effects["selected"]["confirmed"])
    paired_repeats = len(joint_detected & alarms["selected"])
    paired_time = {}
    for fault in ("none", config["fault"]):
        by_arm = {arm: {r["block"]: r["wall_s"] for r in ev if r["arm"] == arm and r["fault"] == fault}
                  for arm in ("full", "selected")}
        differences = [value - by_arm["selected"][b] for b, value in by_arm["full"].items()]
        savings = [1 - by_arm["selected"][b] / value for b, value in by_arm["full"].items()]
        paired_time[fault] = {"median_difference_s": median(differences),
                              "median_fraction_saved": median(savings), "fractions_saved_by_block": savings}
    stats = {"reference_runs": sum(r["stage"] == "reference" for r in rows), "episodes": len(rows),
             "journal_records": len(journal), "restarts": [r for r in journal if r["stage"] == "restart"],
             "fault": config["fault"], "model_sha256": digest(out / "model.json"), "raw_sha256": digest(out / "raw.jsonl"),
             "evaluation_effect": effects, "metrics": metrics, "paired_time": paired_time,
             "retained_on_full_measurements": {"k": len(full_hits & alarms["projected"]), "n": len(full_hits), "fraction": rel},
             "physical_repeat_of_full_hits_on_jointly_confirmed": fraction(paired_repeats, len(joint_detected))}
    table(out / "episodes.csv", detail)
    table(out / "probes.csv", per_probe, ["variant", "block", "fault", "probe", "median", "unit",
                                         "similarity", "threshold", "defective", "cost_s"])
    summary = []
    for arm, m in metrics.items():
        rec, fp = m["confirmed_recall"], m["normal_fpr_completed"]
        timing = m.get("timing", {})
        summary.append({"variant": arm, "tests": len(config["probes"] if arm == "full" else model["subset"]),
                        "confirmed_hits": rec["k"], "confirmed_total": rec["n"], "normal_alarms": fp["k"],
                        "completed_normals": fp["n"], "incomplete_checks": len(m["incomplete_normals"])+len(m["incomplete_faults"]),
                        "estimated_probe_s_healthy": m["predicted_healthy_probe_s"],
                        "median_wall_s_healthy": timing.get("none", {}).get("wall_s"),
                        "median_wall_s_capped": timing.get(config["fault"], {}).get("wall_s")})
    table(out / "summary.csv", summary)
    save(out / "summary.json", stats)
    print(f"Replay verified | {len(rows)} episodes | {config['fault']}")
    print(f"Locked subset: {', '.join(model['subset'])} | calibrated margin {model['margin']}")
    for arm in ("full", "selected"):
        eff, m = effects[arm], metrics[arm]
        rec, fp = m["confirmed_recall"], m["normal_fpr_completed"]
        print(f"{arm:8}  effect {len(eff['confirmed'])}/{config['evaluation_pairs']} (paired p={eff['p']:.5f})  "
              f"detected {rec['k']}/{rec['n']}  false alarms {fp['k']}/{fp['n']}")
        print(f"          median wall: normal {m['timing']['none']['wall_s']:.3f}s | "
              f"capped {m['timing'][config['fault']]['wall_s']:.3f}s")
    print(f"Same full-suite records: selected probes retained {len(full_hits & alarms['projected'])}/{len(full_hits)} full-suite hits.")
    example = next(r for r in ev if r["arm"] == "selected" and r["fault"] != "none")
    control = next(r for r in ev if r["arm"] == "selected" and r["fault"] == "none"
                   and r["block"] == example["block"])
    if control["witness"]["status"] == "ok" and example["witness"]["status"] == "ok":
        base, capped = (median(r["witness"]["results"][0]["samples"]) for r in (control, example))
        print(f"Example block {example['block']+1} witness: {base:.1f} -> {capped:.1f} MiB/s "
              f"({100*(1-capped/base):.1f}% drop)")
    for v in example.get("check", {}).get("results", []):
        s = example.get("decisions", {}).get(v["probe"])
        if s:
            print(f"Example block {example['block']+1}: {v['probe']} {median(v['samples']):.2f} {v['unit']}, "
                  f"similarity {s['similarity']:.4f}, cutoff {model['alpha'][v['probe']]:.4f}, alarm {s['defective']}")
    return 0
