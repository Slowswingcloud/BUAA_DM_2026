"""Command-line runner for task 4."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from dm_assignment.common import ensure_directories, load_config, set_seed, write_json
from dm_assignment.task4.data import load_thyroid_data, split_normal_training
from dm_assignment.task4.evaluate import (
    classification_metrics,
    plot_primary_diagnostics,
    plot_roc_pr,
    plot_threshold_sensitivity,
    threshold_from_normal_scores,
)
from dm_assignment.task4.models import build_estimators, fit_detector


def run(config_path: str | Path) -> pd.DataFrame:
    config = load_config(config_path)
    seed = int(config["seed"])
    set_seed(seed)
    ensure_directories(config["artifacts_dir"], config["figures_dir"], config["tables_dir"])

    data = load_thyroid_data(config["train_file"], config["test_file"], config["label_column"])
    fit_x, calibration_x = split_normal_training(
        data.train_features, float(config["calibration_fraction"]), seed
    )
    test_x = data.test_features.to_numpy(dtype=float)

    estimators = build_estimators(seed)
    primary = config["primary_model"]
    if primary not in estimators:
        raise ValueError(f"Unknown primary model: {primary}")
    test_scores: dict[str, np.ndarray] = {}
    calibration_scores_by_model: dict[str, np.ndarray] = {}
    thresholds: dict[str, float] = {}
    for name, estimator in estimators.items():
        detector = fit_detector(name, estimator, config["scaler"], fit_x)
        calibration_scores = detector.anomaly_score(calibration_x)
        threshold = threshold_from_normal_scores(calibration_scores, float(config["threshold_quantile"]))
        test_scores[name] = detector.anomaly_score(test_x)
        calibration_scores_by_model[name] = calibration_scores
        thresholds[name] = threshold
        joblib.dump(detector, Path(config["artifacts_dir"]) / f"{name}.joblib")

    # Evaluate only after every model and its normal-only threshold are fixed.
    rows = [
        {"model": name, **classification_metrics(data.test_labels, scores, thresholds[name])}
        for name, scores in test_scores.items()
    ]
    metrics_frame = pd.DataFrame(rows).sort_values("model").reset_index(drop=True)
    metrics_frame.to_csv(Path(config["tables_dir"]) / "task4_model_metrics.csv", index=False)

    predictions = pd.DataFrame({"true_label": data.test_labels})
    for name, scores in test_scores.items():
        predictions[f"{name}_score"] = scores
        predictions[f"{name}_prediction"] = (scores > thresholds[name]).astype(int)
    predictions.to_csv(Path(config["artifacts_dir"]) / "test_predictions.csv", index=False)

    plot_roc_pr(data.test_labels, test_scores, Path(config["figures_dir"]) / "roc_pr_curves.png")
    plot_primary_diagnostics(
        fit_x,
        test_x,
        data.test_labels,
        test_scores[primary],
        thresholds[primary],
        data.train_features.columns.tolist(),
        config["figures_dir"],
    )
    plot_threshold_sensitivity(
        calibration_scores_by_model[primary],
        test_scores[primary],
        data.test_labels,
        float(config["threshold_quantile"]),
        Path(config["figures_dir"]) / "threshold_sensitivity.png",
    )
    write_json(
        Path(config["artifacts_dir"]) / "run_summary.json",
        {
            "config": config,
            "fit_samples": len(fit_x),
            "calibration_samples": len(calibration_x),
            "test_samples": len(test_x),
            "test_labels_used_for_training": False,
            "metrics": rows,
        },
    )
    return metrics_frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Run task 4 thyroid anomaly detection.")
    parser.add_argument("--config", default="configs/task4.json")
    args = parser.parse_args()
    print(run(args.config).to_string(index=False))


if __name__ == "__main__":
    main()
