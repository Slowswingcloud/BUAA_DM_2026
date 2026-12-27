"""Next-step CO2 forecasting. Python weather_train.py --data weather.csv --out runs/weather."""
import argparse
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from temporal_windows import regular_window_mask,timestamp_audit

import numpy as np
import torch
from torch import nn


def split_bounds(n):
    return int(n * .70), int(n * .85)


def fit_scaler(train):
    return np.nanmean(train, axis=0), np.maximum(np.nanstd(train, axis=0), 1e-6)


def make_windows(values, target_col, lookback=12):
    indices = np.arange(lookback, len(values))
    x = np.stack([values[i-lookback:i] for i in indices])
    return x, values[indices, target_col], indices


def tabular_features(windows):
    """Five groups derived strictly from the observed lookback window."""
    x = np.asarray(windows)
    return np.concatenate([x[:, -1], x.mean(axis=1), x.std(axis=1),
                           x[:, -1] - x[:, 0], x.max(axis=1) - x.min(axis=1)], axis=1)


def auc_ap(labels, scores):
    labels = np.asarray(labels, dtype=int); scores = np.asarray(scores, dtype=float)
    pos = labels.sum(); neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return None, None
    order = np.argsort(-scores, kind="stable")
    yy = labels[order]
    precision = np.cumsum(yy) / np.arange(1, len(yy) + 1)
    ap = float(precision[yy == 1].mean())
    # Tie-aware Mann-Whitney AUC.
    ranks = np.empty(len(scores), dtype=float)
    ascending = np.argsort(scores, kind="stable")
    sorted_scores = scores[ascending]
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]: end += 1
        ranks[ascending[start:end]] = (start + end + 1) / 2
        start = end
    auc = float((ranks[labels == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))
    return auc, ap


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f); header = next(reader)
        dates, rows = [], []
        for row in reader:
            dates.append(row[0]); rows.append([float(v) if v.strip() and float(v) != -9999 else np.nan for v in row[1:]])
    return dates, header[1:], np.asarray(rows, dtype=np.float32)


def metrics(y, pred):
    err = np.asarray(pred) - np.asarray(y)
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err**2)))}


class GRURegressor(nn.Module):
    def __init__(self, features, hidden=64):
        super().__init__()
        self.gru = nn.GRU(features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.head(self.gru(x)[0][:, -1]).squeeze(-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=30); p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=.001); p.add_argument("--lookback", type=int, default=12)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--device", default="auto")
    p.add_argument("--skip-lightgbm", action="store_true", help="smoke test only; omit LightGBM")
    a = p.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dates, columns, raw = read_csv(a.data)
    target = columns.index("CO2 (ppm)")
    train_end, val_end = split_bounds(len(raw))
    mean, std = fit_scaler(raw[:train_end])
    # Forward fill only, using preceding observations; training medians handle initial gaps.
    filled = raw.copy()
    for j in range(filled.shape[1]):
        last = mean[j]
        for i in range(len(filled)):
            if np.isfinite(filled[i, j]): last = filled[i, j]
            else: filled[i, j] = last
    scaled = (filled - mean) / std
    x, _, indices = make_windows(scaled, target, a.lookback)
    y = raw[indices, target]
    valid = np.isfinite(y) & np.isfinite(raw[indices-1, target]) & regular_window_mask(dates,indices,a.lookback)
    train = (indices < train_end) & valid
    val = (indices >= train_end) & (indices < val_end) & valid
    test = (indices >= val_end) & valid
    # Predict the change from the latest observed CO2; the persistence baseline is zero change.
    y_scaled = (filled[indices, target] - filled[indices-1, target]) / std[target]
    result = {"rows": len(raw), "features": len(columns), "lookback": a.lookback,
              "split": {"train_end": train_end, "val_end": val_end},
              "counts": {"train": int(train.sum()), "val": int(val.sum()), "test": int(test.sum())}}
    result['timestamp_audit']=timestamp_audit(dates,indices,a.lookback)
    # Persistence: last known CO2.
    baseline = raw[indices[test]-1, target]
    result["persistence"] = metrics(y[test], baseline)
    # Ridge: fit on train only; validation selects regularization.
    xx = x.reshape(len(x), -1).astype(np.float64)
    xm = xx[train].mean(0); xs = np.maximum(xx[train].std(0), 1e-6)
    xx = (xx - xm) / xs
    best = None
    for alpha in [1., 10., 100., 1000.]:
        xt = np.column_stack([np.ones(train.sum()), xx[train]])
        reg = np.eye(xt.shape[1]) * alpha; reg[0, 0] = 0
        coef = np.linalg.solve(xt.T @ xt + reg, xt.T @ y[train])
        pred = coef[0] + xx[val] @ coef[1:]
        score = metrics(y[val], pred)["mae"]
        if best is None or score < best[0]: best = (score, alpha, coef)
    _, alpha, coef = best
    ridge_pred = coef[0] + xx[test] @ coef[1:]
    result["ridge"] = {**metrics(y[test], ridge_pred), "alpha": alpha}
    np.savez(out / "ridge.npz", coef=coef, xm=xm, xs=xs, mean=mean, std=std)
    lightgbm_pred = None
    if not a.skip_lightgbm:
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise RuntimeError("LightGBM is required. Run: pip install lightgbm") from exc
        features = tabular_features(x).astype(np.float32)
        delta = y - raw[indices-1, target]
        gbm = lgb.LGBMRegressor(n_estimators=1000, learning_rate=.03, num_leaves=15,
                                max_depth=5, min_child_samples=30, reg_lambda=1.,
                                random_state=a.seed, verbosity=-1, n_jobs=4)
        gbm.fit(features[train], delta[train], eval_set=[(features[val], delta[val])],
                eval_metric="l1", callbacks=[lgb.early_stopping(50, verbose=False)])
        lightgbm_pred = baseline + gbm.predict(features[test], num_iteration=gbm.best_iteration_)
        result["lightgbm"] = {**metrics(y[test], lightgbm_pred), "best_iteration": int(gbm.best_iteration_)}
        gbm.booster_.save_model(str(out / "lightgbm.txt"))
    device = "cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device)
    model = GRURegressor(len(columns)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    tx = torch.from_numpy(x[train].astype(np.float32)); ty = torch.from_numpy(y_scaled[train].astype(np.float32))
    vx = torch.from_numpy(x[val].astype(np.float32)); vy = torch.from_numpy(y_scaled[val].astype(np.float32))
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(tx, ty), batch_size=a.batch_size, shuffle=True)
    best_loss = float("inf"); patience = 0
    for epoch in range(a.epochs):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(); loss = nn.functional.mse_loss(model(bx), by); loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = nn.functional.mse_loss(model(vx.to(device)), vy.to(device)).item()
        print(f"epoch={epoch+1} val_mse={loss:.6f}", flush=True)
        if loss < best_loss - 1e-5:
            best_loss = loss; patience = 0
            torch.save({"state_dict": model.state_dict(), "features": len(columns), "mean": mean, "std": std}, out / "gru.pt")
        else:
            patience += 1
            if patience >= 5: break
    checkpoint = torch.load(out / "gru.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"]); model.eval()
    with torch.no_grad():
        gru_delta = np.concatenate([model(torch.from_numpy(batch.astype(np.float32)).to(device)).cpu().numpy()
            for batch in np.array_split(x[test], max(1, int(np.ceil(test.sum() / a.batch_size))))]) * std[target]
        gru_pred = baseline + gru_delta
    result["gru"] = metrics(y[test], gru_pred)
    with open(out / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["date", "actual", "persistence", "ridge", "gru", "lightgbm"])
        if lightgbm_pred is None: lightgbm_pred = np.full(test.sum(), np.nan)
        w.writerows(zip(np.asarray(dates)[indices[test]], y[test], baseline, ridge_pred, gru_pred, lightgbm_pred))
    (out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__": main()
