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


def test_restart_only_supersedes_the_incomplete_evaluation_block():
    from minisb.checkpoint import active_rows
    trained = {"stage": "train", "block": 7}
    previous = {"stage": "evaluation", "block": 6}
    partial = {"stage": "evaluation", "block": 7, "wall_s": 1}
    restarted = {"stage": "evaluation", "block": 7, "wall_s": 2}
    assert active_rows([trained, previous, partial, {"stage": "restart", "block": 7}, restarted]) == [
        trained, previous, restarted]
