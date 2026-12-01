import numpy as np
import pytest

from minisb import validator


def test_identical_samples_are_fully_similar():
    sample = [10.0, 11.0, 12.0]
    assert validator.similarity(sample, sample) == pytest.approx(1.0)
    assert validator.one_sided_distance(sample, sample) == pytest.approx(0.0)


def test_shifted_constant_sample_gives_relative_gap():
    assert validator.one_sided_distance([50.0], [100.0]) == pytest.approx(0.5)
    assert validator.one_sided_distance([80.0] * 5, [100.0] * 5) == pytest.approx(0.2)


def test_faster_observation_is_not_penalised():
    assert validator.one_sided_distance([120.0, 130.0], [100.0, 110.0]) == pytest.approx(0.0)
    assert validator.distance([120.0, 130.0], [100.0, 110.0]) > 0


def test_distance_is_symmetric_up_to_scale():
    a, b = [1.0, 2.0, 3.0], [2.0, 3.0, 5.0]
    assert validator.distance(a, b, scale=1.0) == pytest.approx(validator.distance(b, a, scale=1.0))


def test_criteria_excludes_outlier_and_keeps_typical_sample():
    healthy = [[100, 101, 99], [100, 102, 98], [101, 100, 99], [60, 61, 59]]
    center, defects = validator.criteria(healthy, alpha=0.9)
    assert defects == [3]
    assert np.median(center) == pytest.approx(100, abs=1.5)


def test_verdict_flags_only_degraded_sample():
    center = np.array([100.0, 101.0, 99.0, 100.5, 99.5])
    assert not validator.verdict([100.2, 99.8, 100.9, 99.1, 100.0], center, 0.95)["defective"]
    assert validator.verdict([90.0, 91.0, 89.0, 90.5, 89.5], center, 0.95)["defective"]


def test_broad_reference_keeps_similarity_bounded():
    ref = [1, 1, 10]
    obs = [0.5] * 3
    assert validator.one_sided_distance(obs, ref) == pytest.approx(3.5)
    assert validator.similarity(obs, ref) == pytest.approx(1 / 4.5)
    assert validator.verdict(obs, ref, 0.3)["defective"]
    assert not validator.verdict(obs, ref, 0.2)["defective"]


def test_monotonic_conversion_preserves_fixed_center_threshold():
    ref = [2, 4, 10]
    old_alpha = 0.8
    for obs in [[0, 0, 0], [1, 4, 9], ref, [10, 12, 15]]:
        distance = validator.one_sided_distance(obs, ref)
        assert validator.verdict(obs, ref, 1 / (2 - old_alpha))["defective"] == (1 - distance <= old_alpha)


@pytest.mark.parametrize("ref", [[], [0, 0], [np.nan], [-1, 1]])
def test_invalid_reference(ref):
    with pytest.raises(ValueError):
        validator.verdict([1], ref, 0.9)


def test_slow_tail_can_trigger_while_the_median_is_unchanged():
    center = [10, 10, 10]
    for observed, expected_score, expected_alarm in [([1, 10, 10], 1 / 1.9, True),
                                                    ([10, 10, 20], 1.0, False)]:
        assert np.median(observed) == np.median(center)
        score = validator.verdict(observed, center, 0.85)
        assert score["similarity"] == pytest.approx(expected_score)
        assert score["defective"] == expected_alarm
