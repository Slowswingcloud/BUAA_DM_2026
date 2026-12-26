"""One-class anomaly models with a unified higher-means-more-anomalous score."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import OneClassSVM


@dataclass
class FittedDetector:
    name: str
    scaler: Any
    estimator: Any

    def anomaly_score(self, features: np.ndarray) -> np.ndarray:
        transformed = self.scaler.transform(features)
        # All supported estimators define larger decision_function values as more normal.
        return -np.asarray(self.estimator.decision_function(transformed), dtype=float)


def make_scaler(name: str) -> Any:
    if name == "robust":
        return RobustScaler(quantile_range=(25.0, 75.0))
    if name == "standard":
        return StandardScaler()
    raise ValueError(f"Unsupported scaler: {name}")


def build_estimators(seed: int) -> dict[str, Any]:
    return {
        "isolation_forest": IsolationForest(
            n_estimators=500,
            max_samples="auto",
            contamination="auto",
            random_state=seed,
            n_jobs=-1,
        ),
        "robust_covariance": EllipticEnvelope(
            contamination=0.05,
            support_fraction=None,
            random_state=seed,
        ),
        "one_class_svm": OneClassSVM(kernel="rbf", gamma="scale", nu=0.05),
        "local_outlier_factor": LocalOutlierFactor(
            n_neighbors=35,
            contamination="auto",
            novelty=True,
            n_jobs=-1,
        ),
    }


def fit_detector(name: str, estimator: Any, scaler_name: str, fit_x: np.ndarray) -> FittedDetector:
    scaler = make_scaler(scaler_name)
    transformed = scaler.fit_transform(fit_x)
    estimator.fit(transformed)
    return FittedDetector(name=name, scaler=scaler, estimator=estimator)
