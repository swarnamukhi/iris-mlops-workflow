import numpy as np
from sklearn.datasets import load_iris

from src.monitor import detect_data_drift


def test_detect_data_drift():
    baseline_X = load_iris().data
    rng = np.random.default_rng(42)
    normal_batch = baseline_X[rng.choice(len(baseline_X), size=40, replace=True)]

    clean_report = detect_data_drift(baseline_X, normal_batch)
    assert clean_report["overall_drift_detected"] is False
    assert clean_report["drifted_features"] == []

    shifted_batch = normal_batch.copy()
    shifted_batch[:, 2] += 2.5
    drift_report = detect_data_drift(baseline_X, shifted_batch)
    assert drift_report["overall_drift_detected"] is True
    assert "petal_length" in drift_report["drifted_features"]