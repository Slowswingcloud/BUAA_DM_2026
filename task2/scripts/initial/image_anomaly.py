"""Image-level anomaly detection with a normal patch feature bank."""
import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms


def greedy_coreset(features, size, seed=42, projection_dim=64):
    """Approximate farthest-first selection in a fixed random projection."""
    n = len(features)
    if size >= n: return torch.arange(n)
    generator = torch.Generator().manual_seed(seed)
    projection = torch.randn(features.shape[1], min(projection_dim, features.shape[1]), generator=generator)
    x = (features.cpu().float() @ projection).to("cuda" if torch.cuda.is_available() else "cpu")
    first = int(torch.argmax(((x - x.mean(0)) ** 2).sum(1)).item())
    chosen = [first]
    distance = ((x - x[first]) ** 2).sum(1)
    distance[first] = -1
    for _ in range(1, size):
        idx = int(torch.argmax(distance).item()); chosen.append(idx)
        distance = torch.minimum(distance, ((x - x[idx]) ** 2).sum(1))
        distance[idx] = -1
    return torch.tensor(chosen, dtype=torch.long)


def ranking_metrics(labels, scores):
    from weather_train import auc_ap
    auc, ap = auc_ap(labels, scores)
    return {"auroc": auc, "ap": ap}


def classification_metrics(labels, scores, threshold):
    labels = np.asarray(labels, dtype=int); pred = np.asarray(scores) >= threshold
    tp = int(((pred == 1) & (labels == 1)).sum()); fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum()); tn = int(((pred == 0) & (labels == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
    return {"threshold": float(threshold), "precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def choose_threshold(labels, scores):
    candidates = np.unique(scores)
    return max(candidates, key=lambda t: classification_metrics(labels, scores, t)["f1"])


class FeatureExtractor(torch.nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        net = models.resnet18(weights=weights)
        self.stem = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2 = net.layer2
        self.layer3 = net.layer3

    def forward(self, x):
        z2 = self.layer2(self.stem(x))
        z3 = self.layer3(z2)
        spatial = z3.shape[-2:]
        z2 = torch.nn.functional.adaptive_avg_pool2d(z2, spatial)
        z = torch.cat([z2, z3], dim=1)
        return torch.nn.functional.normalize(z.flatten(2).transpose(1, 2), dim=-1)


def paths(z, prefix):
    return sorted(n for n in z.namelist() if n.startswith(prefix) and n.lower().endswith((".png", ".jpg", ".jpeg")))


def extract(z, names, model, transform, device, batch_size):
    result = []
    for start in range(0, len(names), batch_size):
        batch = []
        for name in names[start:start+batch_size]:
            with Image.open(io.BytesIO(z.read(name))) as im:
                batch.append(transform(im.convert("RGB")))
        with torch.inference_mode(): result.append(model(torch.stack(batch).to(device)).cpu())
        print(f"features {min(start+batch_size, len(names))}/{len(names)}", flush=True)
    return torch.cat(result)


def score(features, bank, device, chunk=512, return_maps=False):
    bank = bank.to(device)
    scores = []; maps = []
    for sample in features:
        patches = sample.to(device)
        minimum = []
        for part in patches.split(chunk):
            # Unit vectors: cosine distance = 1 - maximum similarity.
            minimum.append(1 - (part @ bank.T).max(dim=1).values)
        patch_scores = torch.cat(minimum).cpu().numpy()
        scores.append(float(patch_scores.max()))
        if return_maps: maps.append(patch_scores)
    return (np.asarray(scores), np.stack(maps)) if return_maps else np.asarray(scores)


def save_heatmaps(z, names, maps, folder, side):
    from matplotlib import colormaps
    folder.mkdir(parents=True, exist_ok=True)
    cmap = colormaps["turbo"]
    for name, values in zip(names, maps):
        with Image.open(io.BytesIO(z.read(name))) as im:
            original = im.convert("RGB").resize((side, side))
        grid = values.reshape(round(np.sqrt(len(values))), -1)
        lo, hi = np.percentile(grid, [5, 95])
        scaled = np.clip((grid - lo) / max(hi-lo, 1e-8), 0, 1)
        heat = Image.fromarray((cmap(scaled)[:, :, :3] * 255).astype(np.uint8)).resize((side, side))
        Image.blend(original, heat, .45).save(folder / (Path(name).stem + ".png"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="Image_Anomaly_Detection.zip")
    p.add_argument("--out", required=True); p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--bank-size", type=int, default=3000); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--candidate-size", type=int, default=12000); p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--device", default="auto"); p.add_argument("--random-weights", action="store_true", help="smoke test only")
    a = p.parse_args(); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device)
    model = FeatureExtractor(pretrained=not a.random_weights).to(device).eval()
    transform = transforms.Compose([transforms.Resize((a.image_size, a.image_size)), transforms.ToTensor(),
                                    transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    overall = {}; all_rows = []
    with zipfile.ZipFile(a.data) as z:
        root = "Image_Anomaly_Detection/"
        labels = json.loads(z.read(root + "image_anomaly_labels.json"))
        for category in ["hazelnut", "zipper"]:
            good = paths(z, root + category + "/train/good/")
            bad = paths(z, root + category + "/train/bad/")
            test = paths(z, root + category + "/test/")
            if not good or not bad or not test: raise ValueError(f"Missing images for {category}")
            permutation = rng.permutation(len(good)); n_train = int(.8 * len(good))
            bank_names = [good[i] for i in permutation[:n_train]]
            val_names = [good[i] for i in permutation[n_train:]] + bad
            print(f"{category}: bank={len(bank_names)} val={len(val_names)} test={len(test)}", flush=True)
            bank_features = extract(z, bank_names, model, transform, device, a.batch_size)
            bank = bank_features.reshape(-1, bank_features.shape[-1])
            if len(bank) > a.candidate_size:
                bank = bank[torch.from_numpy(rng.choice(len(bank), a.candidate_size, replace=False))]
            bank = bank[greedy_coreset(bank, a.bank_size, a.seed)]
            torch.save({"bank": bank, "category": category, "seed": a.seed,
                        "pretrained": not a.random_weights}, out / f"{category}_bank.pt")
            val_features = extract(z, val_names, model, transform, device, a.batch_size)
            val_scores = score(val_features, bank, device)
            val_labels = np.array([0] * (len(val_names)-len(bad)) + [1] * len(bad))
            threshold = choose_threshold(val_labels, val_scores)
            test_features = extract(z, test, model, transform, device, a.batch_size)
            test_scores, test_maps = score(test_features, bank, device, return_maps=True)
            save_heatmaps(z, test, test_maps, out / "heatmaps" / category, a.image_size)
            test_labels = np.array([int(labels[name.removeprefix(root)]["label"] == "bad") for name in test])
            overall[category] = {"test_count": len(test), "validation_count": len(val_names),
                                 "ranking": ranking_metrics(test_labels, test_scores),
                                 "classification": classification_metrics(test_labels, test_scores, threshold)}
            all_rows.extend((category, name.removeprefix(root), int(label), float(s), int(s >= threshold))
                            for name, label, s in zip(test, test_labels, test_scores))
    with open(out / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["category", "image", "actual_bad", "anomaly_score", "predicted_bad"]); w.writerows(all_rows)
    (out / "metrics.json").write_text(json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(overall, indent=2, ensure_ascii=False))


if __name__ == "__main__": main()
