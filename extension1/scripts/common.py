"""Shared anomaly scoring, calibration and experiment provenance."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_recall_fscore_support,
                             balanced_accuracy_score, confusion_matrix)

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parent


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def record_event(kind, **kwargs):
    path = BASE / 'results' / 'events.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps({'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                            'kind': kind, **kwargs}, ensure_ascii=False, allow_nan=False) + '\n')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def grouped_normal_split(x, seed):
    """Keep identical feature rows in one split; no cross-split duplicate leakage."""
    _, groups = np.unique(x, axis=0, return_inverse=True)
    order = np.random.default_rng(seed).permutation(groups.max() + 1)
    a, b = int(.7 * len(order)), int(.85 * len(order))
    return tuple(np.flatnonzero(np.isin(groups, selected)) for selected in (order[:a], order[a:b], order[b:]))


class NormalCalibrator:
    """Split-conformal normal-tail p values; not probabilities of disease."""
    def fit(self, scores):
        self.scores = np.sort(np.asarray(scores, dtype=np.float64))
        if not len(self.scores) or not np.isfinite(self.scores).all():
            raise ValueError('Calibration requires finite normal scores.')
        return self

    def p_values(self, scores):
        scores = np.asarray(scores)
        n_ge = len(self.scores) - np.searchsorted(self.scores, scores, side='left')
        return (1 + n_ge) / (len(self.scores) + 1)


class ScoreNormalizer:
    """Monotone unbounded robust score normalization for fixed-score fusion."""
    def fit(self, scores):
        scores = np.asarray(scores)
        self.center = np.median(scores, axis=0)
        self.scale = np.maximum(np.quantile(scores, .75, axis=0) - np.quantile(scores, .25, axis=0), 1e-8)
        return self

    def transform(self, scores):
        return np.arcsinh((np.asarray(scores) - self.center) / self.scale)


def metrics(y, scores, p_values=None, alpha=.05):
    y, scores = np.asarray(y, dtype=int), np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite predictions')
    result = {'n': len(y), 'n_anomaly': int(y.sum()), 'auroc': float(roc_auc_score(y, scores)),
              'average_precision': float(average_precision_score(y, scores))}
    if p_values is not None:
        pred = np.asarray(p_values) <= alpha
        p, r, f, _ = precision_recall_fscore_support(y, pred, average='binary', zero_division=0)
        result.update({'alpha': alpha, 'precision': float(p), 'recall': float(r), 'f1': float(f),
                       'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
                       'confusion_matrix_tn_fp_fn_tp': confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()})
    return result
