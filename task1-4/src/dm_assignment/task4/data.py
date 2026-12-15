"""Validated loading and leakage-safe splitting for the thyroid dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class ThyroidData:
    train_features: pd.DataFrame
    test_features: pd.DataFrame
    test_labels: np.ndarray


def load_thyroid_data(
    train_file: str | Path,
    test_file: str | Path,
    label_column: str = "label",
) -> ThyroidData:
    train = pd.read_csv(train_file)
    test = pd.read_csv(test_file)

    if label_column in train.columns:
        raise ValueError("Training data must not contain the test label column.")
    if label_column not in test.columns:
        raise ValueError(f"Test data is missing label column: {label_column}")
    if train.columns.tolist() != test.drop(columns=[label_column]).columns.tolist():
        raise ValueError("Train and test feature columns do not match in name and order.")
    if train.empty or test.empty:
        raise ValueError("Train and test datasets must be non-empty.")
    if train.isna().any().any() or test.isna().any().any():
        raise ValueError("The current pipeline requires complete data; missing values were found.")
    test_features = test.drop(columns=[label_column])
    for frame in (train, test_features):
        if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes):
            raise ValueError("All thyroid features must be numeric.")
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError("All thyroid features must be finite.")

    if set(test[label_column].unique()) != {0, 1}:
        raise ValueError("Test labels must contain exactly binary values 0 and 1.")

    return ThyroidData(
        train_features=train.astype(float),
        test_features=test_features.astype(float),
        test_labels=test[label_column].to_numpy(dtype=int),
    )


def split_normal_training(
    features: pd.DataFrame,
    calibration_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 < calibration_fraction < 0.5:
        raise ValueError("calibration_fraction must be between 0 and 0.5.")
    fit, calibration = train_test_split(
        features.to_numpy(dtype=float),
        test_size=calibration_fraction,
        random_state=seed,
        shuffle=True,
    )
    return fit, calibration
