"""Feature preprocessing and clustering models for task 1."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, normalize


@dataclass(frozen=True)
class ProcessedFeatures:
    values: np.ndarray
    scaler: StandardScaler
    pca: PCA


def preprocess_features(
    features: np.ndarray,
    variance: float,
    max_components: int,
    seed: int,
) -> ProcessedFeatures:
    normalized = normalize(features, norm="l2")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(normalized)
    maximum = min(max_components, scaled.shape[0] - 1, scaled.shape[1])
    pca = PCA(n_components=maximum, random_state=seed)
    projected = pca.fit_transform(scaled)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    retained = min(int(np.searchsorted(cumulative, variance) + 1), maximum)
    return ProcessedFeatures(projected[:, :retained], scaler, pca)


def cluster_all(features: np.ndarray, n_clusters: int, seed: int, n_init: int) -> dict[str, np.ndarray]:
    return {
        "kmeans": KMeans(
            n_clusters=n_clusters,
            n_init=n_init,
            random_state=seed,
            algorithm="lloyd",
        ).fit_predict(features),
        "gaussian_mixture": GaussianMixture(
            n_components=n_clusters,
            covariance_type="full",
            n_init=10,
            random_state=seed,
            reg_covar=1e-6,
        ).fit_predict(features),
        "ward": AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit_predict(features),
    }
