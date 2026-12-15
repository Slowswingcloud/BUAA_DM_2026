"""Clustering metrics and figures for task 1."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("artifacts/matplotlib-cache").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import LabelEncoder


def clustering_accuracy(true_labels: np.ndarray, clusters: np.ndarray) -> tuple[float, dict[int, int]]:
    true_values = np.asarray(true_labels, dtype=int)
    cluster_values = np.asarray(clusters, dtype=int)
    size = max(true_values.max(initial=0), cluster_values.max(initial=0)) + 1
    counts = np.zeros((size, size), dtype=int)
    for cluster, true in zip(cluster_values, true_values, strict=True):
        counts[cluster, true] += 1
    rows, cols = linear_sum_assignment(counts.max() - counts)
    mapping = {int(row): int(col) for row, col in zip(rows, cols, strict=True)}
    accuracy = float(sum(counts[row, col] for row, col in zip(rows, cols, strict=True)) / len(true_values))
    return accuracy, mapping


def evaluate_clustering(
    features: np.ndarray,
    clusters: np.ndarray,
    true_labels: list[str],
) -> tuple[dict[str, float], dict[int, int], LabelEncoder]:
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(true_labels)
    accuracy, mapping = clustering_accuracy(encoded, clusters)
    return (
        {
            "silhouette": float(silhouette_score(features, clusters)),
            "calinski_harabasz": float(calinski_harabasz_score(features, clusters)),
            "davies_bouldin": float(davies_bouldin_score(features, clusters)),
            "ari": float(adjusted_rand_score(encoded, clusters)),
            "nmi": float(normalized_mutual_info_score(encoded, clusters)),
            "clustering_accuracy": accuracy,
        },
        mapping,
        encoder,
    )


def plot_projection(
    features: np.ndarray,
    clusters: np.ndarray,
    labels: list[str],
    output_path: str | Path,
) -> None:
    # Clustering may retain just one component for highly correlated features.
    projection = features[:, :2]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    y = projection[:, 1] if projection.shape[1] == 2 else np.zeros(len(features))
    sns.scatterplot(x=projection[:, 0], y=y, hue=clusters, palette="tab10", s=25, ax=axes[0])
    sns.scatterplot(x=projection[:, 0], y=y, hue=labels, palette="tab10", s=25, ax=axes[1])
    axes[0].set_title("PCA projection colored by cluster")
    axes[1].set_title("PCA projection colored by evaluation label")
    for axis in axes:
        axis.set(xlabel="PC1", ylabel="PC2" if projection.shape[1] == 2 else "")
        if projection.shape[1] == 1:
            axis.set_yticks([])
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_contingency(
    clusters: np.ndarray,
    labels: list[str],
    output_path: str | Path,
) -> None:
    table = pd.crosstab(pd.Series(clusters, name="cluster"), pd.Series(labels, name="class"))
    fig, axis = plt.subplots(figsize=(8, 5))
    sns.heatmap(table, annot=True, fmt="d", cmap="Blues", ax=axis)
    axis.set_title("Cluster-class contingency table")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_representatives(
    image_paths: list[Path],
    features: np.ndarray,
    clusters: np.ndarray,
    output_path: str | Path,
    per_cluster: int = 5,
) -> None:
    unique = sorted(np.unique(clusters))
    fig, axes = plt.subplots(len(unique), per_cluster, figsize=(2.2 * per_cluster, 2.2 * len(unique)))
    axes = np.asarray(axes).reshape(len(unique), per_cluster)
    for row, cluster in enumerate(unique):
        indices = np.where(clusters == cluster)[0]
        center = features[indices].mean(axis=0)
        distances = np.linalg.norm(features[indices] - center, axis=1)
        chosen = indices[np.argsort(distances)[:per_cluster]]
        for col, index in enumerate(chosen):
            with Image.open(image_paths[index]) as image:
                axes[row, col].imshow(image.convert("RGB"))
            axes[row, col].set_title(f"cluster {cluster}\n{image_paths[index].name}", fontsize=8)
            axes[row, col].axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
