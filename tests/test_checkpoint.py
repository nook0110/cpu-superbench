from minisb.checkpoint import schedule
from random import Random


def test_paired_schedule_is_balanced_in_both_orders():
    rows = list(schedule(8, ["full", "selected"], Random(42), "cap"))
    assert len(set(rows)) == 32
    assert sum(arm == "full" for _, arm, _ in rows[::4]) == 4
    for a in ("full", "selected"):
        checks = [fault for _, arm, fault in rows if arm == a]
        assert checks[::2].count("cap") == 4
