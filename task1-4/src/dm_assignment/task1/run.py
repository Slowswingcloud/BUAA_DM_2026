"""Command-line runner for task 1."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from dm_assignment.common import ensure_directories, load_config, set_seed, write_json
from dm_assignment.task1.data import discover_images, load_evaluation_labels
from dm_assignment.task1.evaluate import (
    evaluate_clustering,
    plot_contingency,
    plot_projection,
    plot_representatives,
)
from dm_assignment.task1.features import extract_features
from dm_assignment.task1.models import cluster_all, preprocess_features


def run(config_path: str | Path) -> pd.DataFrame:
    config = load_config(config_path)
    seed = int(config["seed"])
    set_seed(seed)
    ensure_directories(config["artifacts_dir"], config["figures_dir"], config["tables_dir"])

    # Training path: labels are deliberately not loaded before features and clusters are fixed.
    image_paths = discover_images(config["image_dir"])
    raw_features = extract_features(image_paths, config["feature_extractor"])
    processed = preprocess_features(
        raw_features,
        float(config["pca_variance"]),
        int(config["pca_max_components"]),
        seed,
    )
    clusterings = cluster_all(
        processed.values,
        int(config["n_clusters"]),
        seed,
        int(config["kmeans_n_init"]),
    )

    # Evaluation path starts here; labels cannot influence the fitted representations or clusters.
    labels = load_evaluation_labels(config["label_file"], image_paths)
    rows: list[dict[str, float | str]] = []
    mappings: dict[str, dict[int, int]] = {}
    for name, clusters in clusterings.items():
        metrics, mapping, _ = evaluate_clustering(processed.values, clusters, labels)
        rows.append({"model": name, **metrics})
        mappings[name] = mapping

    metrics_frame = pd.DataFrame(rows).sort_values("model").reset_index(drop=True)
    metrics_frame.to_csv(Path(config["tables_dir"]) / "task1_model_metrics.csv", index=False)
    primary_clusters = clusterings["kmeans"]
    assignments = pd.DataFrame(
        {
            "file": [path.name for path in image_paths],
            "cluster": primary_clusters,
            "evaluation_label": labels,
        }
    )
    assignments.to_csv(Path(config["artifacts_dir"]) / "cluster_assignments.csv", index=False)
    np.savez_compressed(
        Path(config["artifacts_dir"]) / "features_and_clusters.npz",
        raw_features=raw_features,
        processed_features=processed.values,
        kmeans_clusters=primary_clusters,
    )
    plot_projection(
        processed.values,
        primary_clusters,
        labels,
        Path(config["figures_dir"]) / "pca_projection.png",
    )
    plot_contingency(
        primary_clusters,
        labels,
        Path(config["figures_dir"]) / "contingency_heatmap.png",
    )
    plot_representatives(
        image_paths,
        processed.values,
        primary_clusters,
        Path(config["figures_dir"]) / "cluster_representatives.png",
    )
    write_json(
        Path(config["artifacts_dir"]) / "run_summary.json",
        {
            "config": config,
            "image_count": len(image_paths),
            "raw_feature_dimension": raw_features.shape[1],
            "processed_feature_dimension": processed.values.shape[1],
            "labels_used_for_training": False,
            "metrics": rows,
            "cluster_to_class_index": mappings,
        },
    )
    return metrics_frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Run task 1 unsupervised image clustering.")
    parser.add_argument("--config", default="configs/task1.json")
    args = parser.parse_args()
    print(run(args.config).to_string(index=False))


if __name__ == "__main__":
    main()
