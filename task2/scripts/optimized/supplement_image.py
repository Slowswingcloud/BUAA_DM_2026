"""Validation-only stability check over three independent image splits."""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms

from image_core import (FeatureExtractor, classification_metrics, choose_threshold,
                        extract, greedy_coreset, paths, ranking_metrics, score)
from image_optimize import aggregate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--batch-size", type=int, default=4); p.add_argument("--device", default="auto")
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device)
    model = FeatureExtractor(pretrained=True).to(device).eval()
    transform = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor(),
                                    transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    result = {"design": "training images only; 160 normal bank, 40 normal + 50 bad validation per seed; no test images", "categories": {}}
    with zipfile.ZipFile(a.data) as z:
        for category, improved_k in (("hazelnut", 3), ("zipper", 5)):
            root = f"Image_Anomaly_Detection/{category}/train/"
            good = paths(z, root + "good/"); bad = paths(z, root + "bad/")
            good_features = extract(z, good, model, transform, device, a.batch_size)
            bad_features = extract(z, bad, model, transform, device, a.batch_size)
            records = []
            for seed in a.seeds:
                rng = np.random.default_rng(seed)
                perm = rng.permutation(len(good)); cutoff = int(.8 * len(good))
                bank = good_features[torch.from_numpy(perm[:cutoff])].reshape(-1, good_features.shape[-1])
                if len(bank) > 12000:
                    bank = bank[torch.from_numpy(rng.choice(len(bank), 12000, replace=False))]
                bank = bank[greedy_coreset(bank, 3000, seed)]
                val = torch.cat([good_features[torch.from_numpy(perm[cutoff:])], bad_features])
                labels = np.r_[np.zeros(len(good)-cutoff, dtype=int), np.ones(len(bad), dtype=int)]
                _, maps = score(val, bank, device, return_maps=True)
                for k in (1, improved_k):
                    scores = aggregate(maps, k); threshold = choose_threshold(labels, scores)
                    record = {"category": category, "seed": seed, "topk": k,
                              "ranking": ranking_metrics(labels, scores),
                              "classification": classification_metrics(labels, scores, threshold)}
                    records.append(record); print(json.dumps(record), flush=True)
            result["categories"][category] = records
    (out / "image_stability.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__": main()
