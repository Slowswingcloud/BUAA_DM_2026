"""Rolling-origin validation of V2 versus V3 without using test rows."""
import argparse
import json
from pathlib import Path

import numpy as np

from weather_core import fit_scaler, make_windows, metrics, read_csv,regular_window_mask
from weather_optimize import feature_set


FOLDS = [(10000, 14000), (14000, 18340), (18340, 22270)]


def prepare_fold(raw, target, train_end, val_end, lookback=12,dates=None):
    subset = raw[:val_end].copy()
    mean, std = fit_scaler(subset[:train_end])
    for j in range(subset.shape[1]):
        last = mean[j]
        for i in range(len(subset)):
            if np.isfinite(subset[i, j]): last = subset[i, j]
            else: subset[i, j] = last
    x, _, indices = make_windows((subset-mean)/std, target, lookback)
    y = raw[indices, target]
    previous = raw[indices-1, target]
    valid = np.isfinite(y) & np.isfinite(previous)
    if dates is not None:valid &= regular_window_mask(dates[:val_end],indices,lookback)
    return x, y, previous, (indices < train_end) & valid, (indices >= train_end) & valid


def main():
    p = argparse.ArgumentParser(); p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import lightgbm as lgb
    dates, columns, raw = read_csv(a.data); target = columns.index("CO2 (ppm)")
    records = []
    for fold, (train_end, val_end) in enumerate(FOLDS, 1):
        x, y, previous, train, val = prepare_fold(raw, target, train_end, val_end,dates=dates)
        delta = y - previous
        for variant in ("multiscale", "multiscale_l1"):
            features = feature_set(x, variant).astype(np.float32)
            objective = "regression_l1" if variant.endswith("_l1") else "regression"
            model = lgb.LGBMRegressor(objective=objective, n_estimators=1000, learning_rate=.03,
                num_leaves=15, max_depth=5, min_child_samples=30, reg_lambda=1.,
                random_state=42, verbosity=-1, n_jobs=4)
            model.fit(features[train], delta[train], eval_set=[(features[val], delta[val])],
                      eval_metric="l1", callbacks=[lgb.early_stopping(50, verbose=False)])
            pred = previous[val] + model.predict(features[val], num_iteration=model.best_iteration_)
            record = {"fold": fold, "train_end": train_end, "val_end": val_end,
                      "train_count": int(train.sum()), "val_count": int(val.sum()),
                      "variant": variant, "best_iteration": int(model.best_iteration_),
                      "validation": metrics(y[val], pred)}
            records.append(record); print(json.dumps(record), flush=True)
    (out / "weather_rolling.json").write_text(json.dumps({"folds": FOLDS, "records": records,
        "test_rows_used": False}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__": main()
