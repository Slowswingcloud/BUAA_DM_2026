import numpy as np
import pandas as pd
import pytest

from dm_assignment.task4.data import load_thyroid_data, split_normal_training

from dm_assignment.task4.evaluate import (
    classification_metrics,
    plot_threshold_sensitivity,
    threshold_from_normal_scores,
)


def test_threshold_uses_only_supplied_normal_scores():
    scores = np.arange(100, dtype=float)
    assert threshold_from_normal_scores(scores, 0.95) == np.quantile(scores, 0.95)


def test_calibration_and_fit_are_disjoint():
    fit, calibration = split_normal_training(pd.DataFrame({"x": range(100)}), 0.2, 2026)
    assert (len(fit), len(calibration)) == (80, 20)
    assert not np.intersect1d(fit, calibration).size


@pytest.mark.parametrize("feature,label", [(1, 1.5), (np.inf, 1), ("invalid", 1)])
def test_invalid_test_data_rejected(tmp_path, feature, label):
    train, test = tmp_path / "train.csv", tmp_path / "test.csv"
    pd.DataFrame({"x": [1, 2]}).to_csv(train, index=False)
    pd.DataFrame({"x": [0, feature], "label": [0, label]}).to_csv(test, index=False)
    with pytest.raises(ValueError, match="binary|finite|numeric"):
        load_thyroid_data(train, test)


def test_metrics_expect_larger_scores_to_be_more_anomalous():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    metrics = classification_metrics(labels, scores, threshold=0.5)
    assert metrics["roc_auc"] == 1.0
    assert metrics["f1"] == 1.0
    assert (metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]) == (2, 0, 0, 2)


def test_threshold_sensitivity_writes_figure(tmp_path):
    calibration_scores = np.linspace(0.0, 1.0, 100)
    test_scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    output = tmp_path / "sensitivity.png"
    plot_threshold_sensitivity(calibration_scores, test_scores, labels, 0.95, output)
    assert output.exists()
    assert output.stat().st_size > 0
