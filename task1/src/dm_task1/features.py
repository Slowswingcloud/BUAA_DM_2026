"""Offline handcrafted image features and optional ImageNet ResNet features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def _histogram(values: np.ndarray, bins: int, value_range: tuple[float, float]) -> np.ndarray:
    histogram, _ = np.histogram(values, bins=bins, range=value_range, density=False)
    histogram = histogram.astype(np.float32)
    return histogram / max(histogram.sum(), 1.0)


def _hog(gray: np.ndarray, cells: int = 8, bins: int = 9) -> np.ndarray:
    dy, dx = np.gradient(gray)
    magnitude = np.hypot(dx, dy)
    orientation = (np.degrees(np.arctan2(dy, dx)) + 180.0) % 180.0
    cell_size = gray.shape[0] // cells
    blocks: list[np.ndarray] = []
    for row in range(cells):
        for col in range(cells):
            y0, y1 = row * cell_size, (row + 1) * cell_size
            x0, x1 = col * cell_size, (col + 1) * cell_size
            angles = orientation[y0:y1, x0:x1].ravel()
            weights = magnitude[y0:y1, x0:x1].ravel()
            hist, _ = np.histogram(angles, bins=bins, range=(0.0, 180.0), weights=weights)
            hist = hist.astype(np.float32)
            blocks.append(hist / (np.linalg.norm(hist) + 1e-8))
    return np.concatenate(blocks)


def handcrafted_feature(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        rgb_image = source.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
        hsv_image = rgb_image.convert("HSV")
        thumbnail = source.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR)
    rgb = np.asarray(rgb_image, dtype=np.float32) / 255.0
    hsv = np.asarray(hsv_image, dtype=np.float32) / 255.0
    small = np.asarray(thumbnail, dtype=np.float32).ravel() / 255.0
    gray = np.dot(rgb[..., :3], np.array([0.299, 0.587, 0.114], dtype=np.float32))

    color_hist = np.concatenate(
        [_histogram(rgb[..., channel], 16, (0.0, 1.0)) for channel in range(3)]
        + [_histogram(hsv[..., channel], 16, (0.0, 1.0)) for channel in range(3)]
    )
    moments = np.concatenate(
        [
            rgb.mean(axis=(0, 1)),
            rgb.std(axis=(0, 1)),
            np.quantile(rgb, 0.25, axis=(0, 1)),
            np.quantile(rgb, 0.75, axis=(0, 1)),
        ]
    ).astype(np.float32)
    spatial: list[np.ndarray] = []
    for row in range(4):
        for col in range(4):
            patch = rgb[row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16]
            spatial.extend([patch.mean(axis=(0, 1)), patch.std(axis=(0, 1))])
    return np.concatenate([small, color_hist, moments, np.concatenate(spatial), _hog(gray)]).astype(
        np.float32
    )


def extract_handcrafted(image_paths: list[Path]) -> np.ndarray:
    return np.vstack([handcrafted_feature(path) for path in image_paths])


def extract_resnet50(image_paths: list[Path], batch_size: int = 32) -> np.ndarray:
    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
        from torchvision.models import ResNet50_Weights, resnet50
    except ImportError as exc:
        raise RuntimeError(
            "ResNet features require optional dependencies: pip install -e .[deep]"
        ) from exc

    weights = ResNet50_Weights.DEFAULT
    transform = weights.transforms()

    class ImageDataset(Dataset):
        def __len__(self) -> int:
            return len(image_paths)

        def __getitem__(self, index: int):
            with Image.open(image_paths[index]) as image:
                return transform(image.convert("RGB"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    batches: list[np.ndarray] = []
    with torch.inference_mode():
        for images in DataLoader(ImageDataset(), batch_size=batch_size, shuffle=False):
            batches.append(model(images.to(device)).cpu().numpy())
    return np.vstack(batches).astype(np.float32)


def extract_features(image_paths: list[Path], extractor: str) -> np.ndarray:
    if extractor == "handcrafted":
        return extract_handcrafted(image_paths)
    if extractor == "resnet50_imagenet":
        return extract_resnet50(image_paths)
    raise ValueError(f"Unsupported feature extractor: {extractor}")
