"""Create report figures from prediction CSV files."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def rows(path):
    with open(path, encoding="utf-8", newline="") as f: return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weather", required=True, help="weather predictions.csv")
    p.add_argument("--image", required=True, help="image predictions.csv")
    p.add_argument("--out", required=True)
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    weather = rows(a.weather)
    start = max(0, len(weather) // 2); sample = weather[start:start+288]
    fig, ax = plt.subplots(figsize=(12, 4))
    for key, label in [("actual", "Actual"), ("persistence", "Persistence"), ("ridge", "Ridge"), ("gru", "GRU"), ("lightgbm", "LightGBM")]:
        if key in sample[0] and any(np.isfinite(float(r[key])) for r in sample):
            ax.plot([float(r[key]) for r in sample], label=label, linewidth=1.2)
    ax.set(xlabel="10-minute step", ylabel="CO2 (ppm)", title="Next-step CO2 forecast")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "weather_forecast.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    for category in ("hazelnut", "zipper"):
        data = [r for r in rows(a.image) if r["category"] == category]
        for label, style in [(0, "solid"), (1, "dashed")]:
            scores = [float(r["anomaly_score"]) for r in data if int(r["actual_bad"]) == label]
            if scores: ax.hist(scores, bins=20, alpha=.5, histtype="step", linestyle=style,
                               label=f"{category} {'bad' if label else 'good'}")
    ax.set(xlabel="Anomaly score", ylabel="Image count", title="Test anomaly scores")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "image_scores.png", dpi=160); plt.close(fig)
    print(out)


if __name__ == "__main__": main()
