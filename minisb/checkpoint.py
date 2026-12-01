import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from minisb import validator
from minisb.faults import NETEM, parse
from minisb.worker import qdisc_stats, setup_network

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/checkpoint-2.json"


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
