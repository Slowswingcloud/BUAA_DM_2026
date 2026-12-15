"""Metrics and report figures for thyroid anomaly detection."""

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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def threshold_from_normal_scores(scores: np.ndarray, quantile: float) -> float:
    if not 0.5 < quantile < 1.0:
        raise ValueError("Threshold quantile must be between 0.5 and 1.0.")
    return float(np.quantile(scores, quantile))


def classification_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float | int]:
    predictions = (scores > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def plot_roc_pr(
    labels: np.ndarray,
    model_scores: dict[str, np.ndarray],
    output_path: str | Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, scores in model_scores.items():
        fpr, tpr, _ = roc_curve(labels, scores)
        precision, recall, _ = precision_recall_curve(labels, scores)
        axes[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(labels, scores):.3f})")
        axes[1].plot(recall, precision, label=f"{name} ({average_precision_score(labels, scores):.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="0.6")
    axes[0].set(title="ROC curves", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].axhline(labels.mean(), linestyle="--", color="0.6", label="prevalence")
    axes[1].set(title="Precision-recall curves", xlabel="Recall", ylabel="Precision")
    for axis in axes:
        axis.legend(fontsize=8)
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_primary_diagnostics(
    train_x: np.ndarray,
    test_x: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    feature_names: list[str],
    figures_dir: str | Path,
) -> None:
    figures = Path(figures_dir)
    figures.mkdir(parents=True, exist_ok=True)

    frame = pd.DataFrame({"score": scores, "class": np.where(labels == 1, "disease", "normal")})
    fig, axis = plt.subplots(figsize=(8, 5))
    sns.histplot(
        frame, x="score", hue="class", hue_order=["normal", "disease"],
        bins=50, stat="density", common_norm=False, ax=axis,
    )
    axis.axvline(threshold, color="black", linestyle="--", label=f"threshold={threshold:.3f}")
    axis.set_title("Test anomaly-score distribution")
    axis.legend(
        handles=[
            Patch(facecolor=sns.color_palette()[0], alpha=0.6, label="normal"),
            Patch(facecolor=sns.color_palette()[1], alpha=0.6, label="disease"),
            Line2D([0], [0], color="black", linestyle="--", label=f"threshold={threshold:.3f}"),
        ]
    )
    fig.tight_layout()
    fig.savefig(figures / "score_distribution.png", dpi=180)
    plt.close(fig)

    predictions = (scores > threshold).astype(int)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    fig, axis = plt.subplots(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axis)
    axis.set(xlabel="Predicted label", ylabel="True label", title="Primary-model confusion matrix")
    fig.tight_layout()
    fig.savefig(figures / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    plot_frame = pd.DataFrame(test_x, columns=feature_names)
    plot_frame["class"] = np.where(labels == 1, "disease", "normal")
    melted = plot_frame.melt(id_vars="class", var_name="feature", value_name="value")
    grid = sns.FacetGrid(
        melted,
        col="feature",
        col_wrap=3,
        hue="class",
        sharex=False,
        sharey=False,
        height=2.8,
    )
    grid.map(sns.kdeplot, "value", fill=False, common_norm=False)
    grid.add_legend()
    grid.figure.suptitle("Test feature distributions", y=1.02)
    grid.savefig(figures / "feature_distributions.png", dpi=180, bbox_inches="tight")
    plt.close(grid.figure)

    pca = PCA(n_components=2, random_state=0)
    pca.fit(train_x)
    projected = pca.transform(test_x)
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(
        projected[labels == 0, 0], projected[labels == 0, 1], s=10, alpha=0.35, label="normal"
    )
    axis.scatter(
        projected[labels == 1, 0], projected[labels == 1, 1], s=20, alpha=0.8, label="disease"
    )
    axis.set(title="PCA projection of test samples", xlabel="PC1", ylabel="PC2")
    axis.legend()
    fig.tight_layout()
    fig.savefig(figures / "pca_projection.png", dpi=180)
    plt.close(fig)


def plot_threshold_sensitivity(
    calibration_scores: np.ndarray,
    test_scores: np.ndarray,
    labels: np.ndarray,
    selected_quantile: float,
    output_path: str | Path,
) -> None:
    """Post-hoc diagnostic; it must not be used to retune the selected threshold."""
    quantiles = np.linspace(0.90, 0.995, 20)
    rows = []
    for quantile in quantiles:
        threshold = threshold_from_normal_scores(calibration_scores, float(quantile))
        metrics = classification_metrics(labels, test_scores, threshold)
        rows.append((quantile, metrics["precision"], metrics["recall"], metrics["f1"]))
    values = np.asarray(rows)
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.plot(values[:, 0], values[:, 1], marker="o", label="precision")
    axis.plot(values[:, 0], values[:, 2], marker="o", label="recall")
    axis.plot(values[:, 0], values[:, 3], marker="o", label="F1")
    axis.axvline(selected_quantile, color="black", linestyle="--", label="pre-selected quantile")
    axis.set(
        title="Post-hoc threshold sensitivity",
        xlabel="Normal calibration-score quantile",
        ylabel="Test metric",
        ylim=(0.0, 1.02),
    )
    axis.grid(alpha=0.2)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
