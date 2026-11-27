import numpy as np
import pytest

from ai_pipelines.evaluate import binary_metrics, calibrate, threshold_for_recall


def test_threshold_meets_recall_target():
    rng = np.random.default_rng(0)
    scores = np.concatenate([rng.uniform(0.4, 1.0, 200), rng.uniform(0.0, 0.6, 200)])
    labels = np.array([1] * 200 + [0] * 200)
    for target in (0.8, 0.9, 0.95, 0.99):
        t = threshold_for_recall(scores, labels, target)
        assert binary_metrics(scores, labels, t)["recall"] >= target


def test_stricter_target_gives_lower_threshold():
    rng = np.random.default_rng(1)
    scores, labels = rng.uniform(0, 1, 500), rng.integers(0, 2, 500)
    assert threshold_for_recall(scores, labels, 0.97) <= threshold_for_recall(scores, labels, 0.90)


def test_threshold_is_clamped():
    scores, labels = np.array([0.001, 0.002]), np.array([1, 1])
    assert threshold_for_recall(scores, labels, 1.0) == pytest.approx(0.05)


def test_binary_metrics_counts():
    m = binary_metrics(np.array([0.9, 0.8, 0.2, 0.1]), np.array([1, 0, 1, 0]), 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["precision"] == m["recall"] == 0.5


def test_calibrate_reports_every_region():
    scores = np.linspace(0, 1, 100)
    labels = (scores > 0.5).astype(int)
    result = calibrate(scores, labels, scores, labels)
    assert result["roc_auc"] == 1.0
    assert {"EU", "US", "DEFAULT", "ASIA", "MIDDLE_EAST"} <= set(result["regions"])
