from minisb.checkpoint import confirmation, schedule
from random import Random


def test_confirmation_uses_independent_pairs_and_gate_per_block():
    cfg = {"fault": "net_rate:500mbit", "min_drop": 0.05, "effect_p": 0.01}
    rows = []
    for block in range(9):
        for fault in ("none", cfg["fault"]):
            rate = 100 if fault == "none" else (97 if block == 7 else 50)
            rows.append({"block": block, "fault": fault, "installed": block != 8,
                         "witness": {"status": "ok", "results": [{"samples": [rate] * 5}]}})
    result = confirmation(rows, cfg)
    assert result["p"] == 1 / 256
    assert result["confirmed"] == list(range(7))
    assert 8 not in result["ratios"]
    assert confirmation(rows[:12], cfg)["confirmed"] == []


def test_paired_schedule_is_balanced_in_both_orders():
    rows = list(schedule(8, ["full", "selected"], Random(42), "cap"))
    assert len(set(rows)) == 32
    assert sum(arm == "full" for _, arm, _ in rows[::4]) == 4
    for a in ("full", "selected"):
        checks = [fault for _, arm, fault in rows if arm == a]
        assert checks[::2].count("cap") == 4


def test_timeouts_are_retained_in_confirmed_recall(tmp_path):
    import json
    from minisb.checkpoint import fit, save
    from minisb.checkpoint_report import report

    cfg = {"fault": "net_rate:500mbit", "witness": "net_throughput", "min_drop": 0.05, "effect_p": 0.01,
           "criteria_alpha": 0.8, "probes": ["net_throughput"], "margin_grid": [0.05],
           "max_training_fpr": 0.05, "p0": 0.05, "evaluation_pairs": 8}

    def row(stage, block, arm, fault):
        value = 100 if fault == "none" else 10
        result = {"probe": "net_throughput", "samples": [value], "cost_seconds": 1.0, "unit": "MiB/s"}
        good = {"status": "ok", "results": [result]}
        return {"stage": stage, "block": block, "arm": arm, "fault": fault, "installed": True,
                "witness": good, "check": {"status": "timeout"} if stage == "evaluation" else good,
                "wall_s": 30, "instrumented_s": 31}

    rows = [row("reference", 0, "full", "none")]
    for stage, arms in [("train", ["full"]), ("evaluation", ["full", "selected"])]:
        rows.extend(row(stage, b, a, f) for b in range(8) for a in arms for f in ("none", cfg["fault"]))
    save(tmp_path / "config.json", cfg)
    save(tmp_path / "model.json", fit(rows, cfg))
    (tmp_path / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report(tmp_path)
    stats = json.loads((tmp_path / "summary.json").read_text())
    metric = stats["metrics"]["selected"]
    assert metric["confirmed_recall"]["k"] == 0 and metric["confirmed_recall"]["n"] == 8
    assert metric["normal_fpr_completed"]["fraction"] is None
    assert metric["normal_alarm_fraction_bounds"] == [0, 1]
    assert stats["retained_on_full_measurements"]["fraction"] is None
    assert (tmp_path / "probes.csv").read_text().count("\n") == 1


def test_restart_only_supersedes_the_incomplete_evaluation_block():
    from minisb.checkpoint import active_rows
    trained = {"stage": "train", "block": 7}
    previous = {"stage": "evaluation", "block": 6}
    partial = {"stage": "evaluation", "block": 7, "wall_s": 1}
    restarted = {"stage": "evaluation", "block": 7, "wall_s": 2}
    assert active_rows([trained, previous, partial, {"stage": "restart", "block": 7}, restarted]) == [
        trained, previous, restarted]
