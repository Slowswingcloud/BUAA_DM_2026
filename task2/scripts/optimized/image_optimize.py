"""Validation-only selection of image score aggregation and resolution."""
import argparse
import csv
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms

from image_core import (FeatureExtractor, classification_metrics, choose_threshold,
                        extract, greedy_coreset, paths, ranking_metrics, save_heatmaps, score)


def aggregate(maps, topk):
    k = min(topk, maps.shape[1])
    return np.sort(maps, axis=1)[:, -k:].mean(axis=1)


def candidate_key(record):
    # AP chooses ranking first; F1 resolves ties on the validation set.
    return (record["ranking"]["ap"], record["classification"]["f1"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p.add_argument("--sizes", nargs="+", type=int, default=[256, 384])
    p.add_argument("--topks", nargs="+", type=int, default=[1, 3, 5])
    p.add_argument("--batch-size", type=int, default=4); p.add_argument("--bank-size", type=int, default=3000)
    p.add_argument("--candidate-size", type=int, default=12000); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto"); p.add_argument("--skip-test", action="store_true")
    a = p.parse_args(); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device)
    model = FeatureExtractor(pretrained=True).to(device).eval()
    root = "Image_Anomaly_Detection/"
    selection = {}; predictions = []
    rng_split = np.random.default_rng(a.seed)
    with zipfile.ZipFile(a.data) as z:
        labels = json.loads(z.read(root + "image_anomaly_labels.json"))
        for category in ("hazelnut", "zipper"):
            good = paths(z, root + category + "/train/good/")
            bad = paths(z, root + category + "/train/bad/")
            test = paths(z, root + category + "/test/")
            perm = rng_split.permutation(len(good)); cutoff = int(.8 * len(good))
            bank_names = [good[i] for i in perm[:cutoff]]
            val_names = [good[i] for i in perm[cutoff:]] + bad
            val_labels = np.array([0] * (len(val_names)-len(bad)) + [1] * len(bad))
            candidates = []; best = None
            for side in a.sizes:
                transform = transforms.Compose([transforms.Resize((side, side)), transforms.ToTensor(),
                    transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
                print(f"{category} size={side}: extracting bank and validation features", flush=True)
                bank_features = extract(z, bank_names, model, transform, device, a.batch_size)
                bank = bank_features.reshape(-1, bank_features.shape[-1])
                rng_candidates = rng_split if side == 256 else np.random.default_rng(a.seed + side)
                if len(bank) > a.candidate_size:
                    bank = bank[torch.from_numpy(rng_candidates.choice(len(bank), a.candidate_size, replace=False))]
                bank = bank[greedy_coreset(bank, a.bank_size, a.seed)]
                val_features = extract(z, val_names, model, transform, device, a.batch_size)
                _, val_maps = score(val_features, bank, device, return_maps=True)
                for k in a.topks:
                    s = aggregate(val_maps, k)
                    threshold = choose_threshold(val_labels, s)
                    record = {"size": side, "topk": k, "threshold": float(threshold),
                              "ranking": ranking_metrics(val_labels, s),
                              "classification": classification_metrics(val_labels, s, threshold)}
                    candidates.append(record)
                    if best is None or candidate_key(record) > candidate_key(best[0]):
                        best = (record, bank.clone(), transform)
                del bank_features, val_features, val_maps
            selected, bank, transform = best
            selection[category] = {"candidates": candidates, "selected": selected}
            print(f"Selected {category}: size={selected['size']} topk={selected['topk']} validation AP={selected['ranking']['ap']:.4f}", flush=True)
            if a.skip_test: continue
            torch.save({"bank": bank, "size": selected["size"], "topk": selected["topk"], "seed": a.seed}, out / f"{category}_bank.pt")
            test_features = extract(z, test, model, transform, device, a.batch_size)
            _, test_maps = score(test_features, bank, device, return_maps=True)
            test_scores = aggregate(test_maps, selected["topk"])
            test_labels = np.array([int(labels[name.removeprefix(root)]["label"] == "bad") for name in test])
            selection[category]["test"] = {"ranking": ranking_metrics(test_labels, test_scores),
                "classification": classification_metrics(test_labels, test_scores, selected["threshold"])}
            save_heatmaps(z, test, test_maps, out / "heatmaps" / category, selected["size"])
            predictions += [(category, name.removeprefix(root), int(y), float(s), int(s >= selected["threshold"]))
                            for name, y, s in zip(test, test_labels, test_scores)]
    (out / "experiments.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
    if not a.skip_test:
        with open(out / "predictions.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f); w.writerow(["category", "image", "actual_bad", "anomaly_score", "predicted_bad"]); w.writerows(predictions)
    print(json.dumps({k:v["selected"] for k,v in selection.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
