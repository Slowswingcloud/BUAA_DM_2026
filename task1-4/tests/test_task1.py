from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dm_assignment.task1 import run as pipeline
from dm_assignment.task1.features import handcrafted_feature

from dm_assignment.task1.evaluate import clustering_accuracy


def test_clustering_accuracy_is_permutation_invariant():
    true = np.array([0, 0, 1, 1, 2, 2])
    clusters = np.array([2, 2, 0, 0, 1, 1])
    accuracy, mapping = clustering_accuracy(true, clusters)
    assert accuracy == 1.0
    assert mapping == {0: 1, 1: 2, 2: 0}


def test_image_features_are_finite(tmp_path):
    path = tmp_path / "sample.png"
    Image.new("RGB", (32, 32), "white").save(path)
    features = handcrafted_feature(path)
    assert features.shape == (1548,)
    assert np.isfinite(features).all()


def test_clusters_are_fixed_before_loading_labels(tmp_path, monkeypatch):
    events = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pipeline, "discover_images", lambda _: [])
    monkeypatch.setattr(pipeline, "extract_features", lambda *_: np.eye(10))
    monkeypatch.setattr(pipeline, "cluster_all", lambda *_: events.append("cluster"))

    def read_labels(*args):
        events.append("labels")
        raise FileNotFoundError("evaluation only")

    monkeypatch.setattr(pipeline, "load_evaluation_labels", read_labels)
    with pytest.raises(FileNotFoundError, match="evaluation only"):
        pipeline.run(Path(__file__).resolve().parents[1] / "configs/task1.json")
    assert events == ["cluster", "labels"]
