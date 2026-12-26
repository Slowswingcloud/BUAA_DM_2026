"""Image discovery and evaluation-label loading for task 1."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image


def discover_images(image_dir: str | Path) -> list[Path]:
    paths = sorted(Path(image_dir).glob("*.png"))
    if not paths:
        raise ValueError(f"No PNG images found in {image_dir}")
    names = [path.name for path in paths]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate image names were found.")
    for path in paths:
        with Image.open(path) as image:
            image.verify()
    return paths


def load_evaluation_labels(label_file: str | Path, image_paths: list[Path]) -> list[str]:
    with Path(label_file).open("r", encoding="utf-8") as stream:
        mapping = json.load(stream)
    expected = {path.name for path in image_paths}
    actual = set(mapping)
    if expected != actual:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"Label/image mismatch. missing={missing[:5]}, extra={extra[:5]}")
    return [str(mapping[path.name]) for path in image_paths]
