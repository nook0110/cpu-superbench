import json
import os
import signal
import subprocess
import sys

import numpy as np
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
