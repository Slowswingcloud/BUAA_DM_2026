"""Select LightGBM feature/objective variants on chronological validation only."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from weather_core import fit_scaler, make_windows, metrics, read_csv, split_bounds, tabular_features, regular_window_mask, timestamp_audit


def feature_set(windows, variant):
    base = tabular_features(windows)
    if variant == "stats": return base
    lags = np.concatenate([base, windows.reshape(len(windows), -1)], axis=1)
    if variant == "lags": return lags
    if variant in ("multiscale", "multiscale_l1"):
        extra = []
        for length in (3, 6):
            part = windows[:, -length:]
            extra.extend([part.mean(1), part.std(1), part[:, -1] - part[:, 0]])
        return np.concatenate([lags] + extra, axis=1)
    raise ValueError(variant)


def prepare(path, lookback=12):
    dates, columns, raw = read_csv(path)
    target = columns.index("CO2 (ppm)")
    train_end, val_end = split_bounds(len(raw))
    mean, std = fit_scaler(raw[:train_end])
    filled = raw.copy()
    for j in range(filled.shape[1]):
        last = mean[j]
        for i in range(len(filled)):
            if np.isfinite(filled[i, j]): last = filled[i, j]
            else: filled[i, j] = last
    x, _, indices = make_windows((filled-mean)/std, target, lookback)
    y = raw[indices, target]
    valid = np.isfinite(y) & np.isfinite(raw[indices-1, target]) & regular_window_mask(dates,indices,lookback)
    masks = {"train": (indices < train_end) & valid,
             "val": (indices >= train_end) & (indices < val_end) & valid,
             "test": (indices >= val_end) & valid}
    return dates, x, y, raw[indices-1, target], indices, masks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--skip-test", action="store_true")
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    try: import lightgbm as lgb
    except ImportError as exc: raise RuntimeError("Install lightgbm[scikit-learn]>=4.0") from exc
    dates, x, y, previous, indices, masks = prepare(a.data)
    delta = y - previous
    candidates = []; best = None
    for variant in ("stats", "lags", "multiscale", "multiscale_l1"):
        features = feature_set(x, variant).astype(np.float32)
        objective = "regression_l1" if variant.endswith("_l1") else "regression"
        model = lgb.LGBMRegressor(objective=objective, n_estimators=1000, learning_rate=.03,
            num_leaves=15, max_depth=5, min_child_samples=30, reg_lambda=1.,
            random_state=a.seed, verbosity=-1, n_jobs=4)
        model.fit(features[masks["train"]], delta[masks["train"]],
            eval_set=[(features[masks["val"]], delta[masks["val"]])],
            eval_metric="l1", callbacks=[lgb.early_stopping(50, verbose=False)])
        pred = previous[masks["val"]] + model.predict(features[masks["val"]], num_iteration=model.best_iteration_)
        record = {"variant": variant, "objective": objective, "feature_count": features.shape[1],
                  "best_iteration": int(model.best_iteration_), "validation": metrics(y[masks["val"]], pred)}
        candidates.append(record)
        print(json.dumps(record), flush=True)
        key = (record["validation"]["mae"], record["validation"]["rmse"])
        if best is None or key < best[0]: best = (key, record, model, features)
    _, selected, model, features = best
    result = {"candidates": candidates, "selected": selected,
              "counts": {k:int(v.sum()) for k,v in masks.items()}}
    result['timestamp_audit']=timestamp_audit(dates,indices,12)
    if not a.skip_test:
        test = masks["test"]
        pred = previous[test] + model.predict(features[test], num_iteration=model.best_iteration_)
        result["test"] = {"lightgbm": metrics(y[test], pred),
                          "persistence": metrics(y[test], previous[test])}
        model.booster_.save_model(str(out / "selected_lightgbm.txt"))
        with open(out / "predictions.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f); w.writerow(["date", "actual", "persistence", "selected_lightgbm"])
            w.writerows(zip(np.asarray(dates)[indices[test]], y[test], previous[test], pred))
    (out / "experiments.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Selected {selected['variant']} by validation MAE", flush=True)


if __name__ == "__main__": main()
