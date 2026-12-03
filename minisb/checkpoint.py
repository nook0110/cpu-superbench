import argparse
import hashlib
import json
import os
import platform
import random
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy import __version__ as scipy_version
from scipy.stats import binomtest

from minisb import selector, validator
from minisb.faults import NETEM, parse
from minisb.worker import qdisc_stats, setup_network

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/checkpoint-2.json"


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worker(names, count, config, work):
    cmd = [sys.executable, "-m", "minisb.worker", "--probes", ",".join(names),
           "--repeats", str(count), "--warmup", str(config["warmup_s"]),
           "--window", str(config["window_s"]), "--workdir", str(work)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, start_new_session=True)
    try:
        stdout, stderr = proc.communicate(timeout=config["timeout_s"])
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        return {"status": "timeout"}
    if proc.returncode:
        return {"status": "error", "error": stderr[-2000:]}
    data = json.loads(stdout)
    valid = [r["probe"] for r in data["results"]] == names and all(
        r["check_passed"] and len(r["samples"]) == count and
        all(np.isfinite(v) and v > 0 for v in r["samples"]) for r in data["results"])
    return {**data, "status": "ok" if valid else "invalid"}


def decisions(results, model):
    return {r["probe"]: validator.verdict(r["samples"], model["centers"][r["probe"]],
                                           model["alpha"][r["probe"]]) for r in results}


def telemetry(cpu):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
    return {"load1": os.getloadavg()[0], "frequency_khz": int(path.read_text()) if path.exists() else None}


def collect(config, work, stage, block, arm, fault, names, model):
    kind, level = parse(fault)
    netem = NETEM[kind].format(level) if kind != "none" else ""
    start = time.monotonic()
    row = {"stage": stage, "block": block, "arm": arm, "fault": fault, "probes": names,
           "utc": datetime.now(timezone.utc).isoformat(), "before": telemetry(config["cpu"])}
    try:
        setup_network(netem)
        row["qdisc"] = qdisc_stats()
        row["installed"] = (netem in row["qdisc"].lower() if netem else
                            "noqueue" in row["qdisc"].lower() and "netem" not in row["qdisc"])
        witness = config["witness"]
        row["witness"] = worker([witness], config["witness_samples"], config, work)
        start_check = time.monotonic()
        row["check"] = worker(names, config["samples"], config, work)
        if model and row["check"]["status"] == "ok":
            row["decisions"] = decisions(row["check"]["results"], model)
            row["alarm"] = any(v["defective"] for v in row["decisions"].values())
        row["wall_s"] = time.monotonic() - start_check
    finally:
        if netem:
            subprocess.run(["tc", "qdisc", "del", "dev", "lo", "root"], check=True)
    row["instrumented_s"] = time.monotonic() - start
    row["after"] = telemetry(config["cpu"])
    return row


def confirmation(rows, config):
    pairs = {}
    for row in rows:
        pairs.setdefault(row["block"], {})[row["fault"]] = row
    ratios = {}
    for block, pair in pairs.items():
        valid = all(s in pair and pair[s]["installed"] and pair[s]["witness"]["status"] == "ok"
                    for s in ("none", config["fault"]))
        if valid:
            def rate(spec):
                return median(pair[spec]["witness"]["results"][0]["samples"])
            ratios[block] = rate(config["fault"]) / rate("none")
    signs = [r < 1 for r in ratios.values() if r != 1]
    p_value = binomtest(sum(signs), len(signs), 0.5, alternative="greater").pvalue if signs else 1.0
    confirmed = [b for b, r in ratios.items() if r <= 1 - config["min_drop"] and p_value < config["effect_p"]]
    return {"ratios": ratios, "p": p_value, "confirmed": confirmed}


def fit(rows, config):
    refs = [r for r in rows if r["stage"] == "reference"]
    train = [r for r in rows if r["stage"] == "train"]
    if any(r["check"]["status"] != "ok" or not r["installed"] for r in refs + train):
        raise ValueError("incomplete reference or training suite; inspect raw.jsonl")
    names = config["probes"]
    centers, rejects = {}, {}
    for name in names:
        samples = [v["samples"] for r in refs for v in r["check"]["results"] if v["probe"] == name]
        center, rejects[name] = validator.criteria(samples, config["criteria_alpha"])
        centers[name] = center.tolist()
    scores = [decisions(r["check"]["results"], {"alpha": dict.fromkeys(names, 0), "centers": centers}) for r in train]
    healthy = [i for i, r in enumerate(train) if r["fault"] == "none"]
    def bounds(indices, margin):
        return {n: max(0.0, min(scores[i][n]["similarity"] for i in indices) - margin) for n in names}

    loo_alarms = {}
    for margin in config["margin_grid"]:
        count = 0
        for i in healthy:
            thresholds = bounds([j for j in healthy if j != i], margin)
            count += any(scores[i][n]["similarity"] <= thresholds[n] for n in names)
        loo_alarms[margin] = count
    eligible = [m for m, k in loo_alarms.items() if k / len(healthy) <= config["max_training_fpr"]]
    if not eligible:
        raise ValueError("no margin meets the training suite false-alarm constraint")
    margin = min(eligible)
    alpha = bounds(healthy, margin)
    effect = confirmation(train, config)
    confirmed = set(effect["confirmed"])
    hits = {n: {r["block"] for i, r in enumerate(train) if r["fault"] != "none" and
                r["block"] in confirmed and scores[i][n]["similarity"] <= alpha[n]} for n in names}
    costs = {n: mean(v["cost_seconds"] for i in healthy for v in train[i]["check"]["results"]
                     if v["probe"] == n) for n in names}
    chosen = selector.greedy(costs, hits, target=config["p0"])
    return {"centers": centers, "rejected_reference_indices": rejects, "alpha": alpha,
            "margin": margin, "training_loo_suite_alarms": loo_alarms,
            "train_effect": effect, "train_hits": {n: sorted(v) for n, v in hits.items()},
            "healthy_cost_s": costs, "selection_order": chosen,
            "subset": [n for n in names if n in chosen]}


def schedule(pairs, arms, rng, fault):
    def balanced():
        seq = [i % 2 for i in range(pairs)]
        rng.shuffle(seq)
        return seq
    order = balanced()
    flip = {arm: balanced() for arm in arms}
    for b in range(pairs):
        for arm in arms[::(-1 if order[b] else 1)]:
            conditions = [fault, "none"] if flip[arm][b] else ["none", fault]
            for spec in conditions:
                yield b, arm, spec


def acquire(out, config_path):
    links = json.loads(subprocess.check_output(["ip", "-j", "link"]))
    if [v["ifname"] for v in links] != ["lo"]:
        raise RuntimeError("fresh loopback-only namespace required")
    os.sched_setaffinity(0, {json.loads(config_path.read_text())["cpu"]})
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads(config_path.read_text())
    save(out / "config.json", config)
    save(out / "environment.json", {"platform": platform.platform(), "python": platform.python_version(),
         "numpy": np.__version__, "scipy": scipy_version, "affinity": sorted(os.sched_getaffinity(0)),
         "blas_threads": os.environ["OPENBLAS_NUM_THREADS"],
         "interfaces": json.loads(subprocess.check_output(["ip", "-j", "link"])),
         "cpu_model": next(x.split(':', 1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines()
                           if x.startswith('model name'))})
    rng = random.Random(config["seed"])
    rows = []
    with tempfile.TemporaryDirectory(dir=out) as tmp, (out / "raw.jsonl").open("x", buffering=1) as log:
        def episode(stage, block, arm, fault, model=None):
            names = model["subset"] if arm == "selected" else config["probes"]
            row = collect(config, Path(tmp), stage, block, arm, fault, names, model)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            print(f"{stage:10} {block+1:2}  {arm:8} {fault:16} {row['check']['status']:8} "
                  f"{row['wall_s']:.3f}s  alarm={row.get('alarm', 'unscored')}", flush=True)
            if fault != "none":
                time.sleep(config["cooldown_s"])
        for i in range(config["reference_runs"]):
            episode("reference", i, "full", "none")
        for b, arm, spec in schedule(config["training_pairs"], ["full"], rng, config["fault"]):
            episode("train", b, arm, spec)
        model = fit(rows, config)
        save(out / "model.json", model)
        print(f"Frozen subset={model['subset']}, margin={model['margin']}, sha256={digest(out/'model.json')}", flush=True)
        for b, arm, spec in schedule(config["evaluation_pairs"], ["full", "selected"], rng, config["fault"]):
            episode("evaluation", b, arm, spec, model)
    return summarize(out)


def active_rows(raw):
    rows = []
    for row in raw:
        if row["stage"] == "restart":
            rows = [r for r in rows if r["stage"] != "evaluation" or r["block"] < row["block"]]
        else:
            rows.append(row)
    return rows


def resume(out):
    links = json.loads(subprocess.check_output(["ip", "-j", "link"]))
    if [v["ifname"] for v in links] != ["lo"]:
        raise RuntimeError("fresh loopback-only namespace required")
    config = json.loads((out / "config.json").read_text())
    os.sched_setaffinity(0, {config["cpu"]})
    raw = out / "raw.jsonl"
    rows = active_rows([json.loads(line) for line in raw.read_text().splitlines()])
    model = json.loads((out / "model.json").read_text())
    if json.loads(json.dumps(fit(rows, config))) != model:
        raise ValueError("stored model differs from saved training data")
    rng = random.Random(config["seed"])
    list(schedule(config["training_pairs"], ["full"], rng, config["fault"]))
    planned = list(schedule(config["evaluation_pairs"], ["full", "selected"], rng, config["fault"]))
    seen = [(r["block"], r["arm"], r["fault"]) for r in rows if r["stage"] == "evaluation"]
    if seen != planned[:len(seen)] or len(seen) == len(planned):
        raise ValueError("resume requires a correctly ordered incomplete evaluation")
    first = planned[len(seen)][0]
    print(f"Resume block {first+1} in full; frozen model sha256={digest(out/'model.json')}", flush=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp, raw.open("a", buffering=1) as log:
        log.write(json.dumps({"stage": "restart", "block": first, "utc": datetime.now(timezone.utc).isoformat(),
                              "superseded_episodes": sum(b == first for b, _, _ in seen)}) + "\n")
        for b, arm, spec in planned:
            if b < first:
                continue
            names = model["subset"] if arm == "selected" else config["probes"]
            row = collect(config, Path(tmp), "evaluation", b, arm, spec, names, model)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            print(f"evaluation {b+1:2}  {arm:8} {spec:16} {row['check']['status']:8} "
                  f"{row['wall_s']:.3f}s  alarm={row.get('alarm')}", flush=True)
            if spec != "none":
                time.sleep(config["cooldown_s"])
    return summarize(out)


def summarize(out):
    from minisb.checkpoint_report import report
    return report(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "resume", "report", "_isolated", "_resume"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    if args.action in ("run", "resume"):
        if args.action == "run" and args.output.exists():
            parser.error("output already exists; choose a fresh directory")
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        os.execvpe("unshare", ["unshare", "-rn", sys.executable, "-m", "minisb.checkpoint",
                               "_isolated" if args.action == "run" else "_resume", str(args.output), "--config", str(args.config)], env)
    if args.action == "_resume":
        return resume(args.output)
    return acquire(args.output, args.config) if args.action == "_isolated" else summarize(args.output)


if __name__ == "__main__":
    sys.exit(main())
