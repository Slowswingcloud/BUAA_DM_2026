"""Develop/select tabular detectors using TRAIN data only; test evaluated separately."""
import argparse
import csv
import io
import json
import re
import time
import zipfile
import numpy as np
import joblib
from sklearn.preprocessing import RobustScaler
from common import BASE, ROOT, metrics, save_json, digest, record_event, NormalCalibrator, ScoreNormalizer, grouped_normal_split
from detectors import VectorDetector


def read_train():
    with zipfile.ZipFile(ROOT / 'thyroid.zip') as z:
        a = np.genfromtxt(io.BytesIO(z.read('thyroid/train-set.csv')), delimiter=',', skip_header=1)
    assert a.shape == (1839, 6) and np.isfinite(a).all()
    return a


def synthetic_sets(fit, dev, seed):
    rng = np.random.default_rng(seed)
    scaler = RobustScaler().fit(fit)
    z = scaler.transform(dev)
    m = 4
    base = np.tile(z, (m, 1))
    shuffled = np.column_stack([rng.permutation(base[:, j]) for j in range(base.shape[1])])
    shifted = base.copy()
    for i in range(len(shifted)):
        j = rng.integers(0, shifted.shape[1])
        shifted[i, j] += rng.choice([-1, 1]) * rng.uniform(2, 6)
    lo, hi = np.quantile(scaler.transform(fit), [.01, .99], axis=0)
    uniform = rng.uniform(lo - .5 * (hi - lo), hi + .5 * (hi - lo), size=base.shape)
    return {name: scaler.inverse_transform(v) for name, v in
            [('dependency_shuffle', shuffled), ('coordinate_shift', shifted), ('uniform_box', uniform)]}


def specs():
    result = []
    for scale in ['standard', 'robust', 'quantile']:
        for kind, ks in [('knn', [1, 5, 10, 30]), ('density_knn', [5, 10, 30]), ('lof', [10, 30]),
                         ('iforest', [10]), ('ocsvm', [10]), ('mahalanobis', [10]),
                         ('gmm', [1, 3, 6]), ('pca', [2, 4]), ('marginal_tail', [10]),
                         ('subspace_knn', [5, 20])]:
            for k in ks:
                result.append({'kind': kind, 'scale': scale, 'k': k})
    result.append({'kind': 'conditional', 'scale': 'robust', 'k': 10})
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--round', type=int, choices=[1,2], default=1)
    p.add_argument('--tag',default='',help='Fresh experiment suffix, e.g. reproduction; preserves published results')
    args = p.parse_args()
    x = read_train()
    fit_idx, cal_idx, dev_idx = grouped_normal_split(x, args.seed)
    fit, cal, dev = x[fit_idx], x[cal_idx], x[dev_idx]
    anomalies = synthetic_sets(fit, dev, args.seed + 70)
    folder = BASE / 'results' / f'tabular_grouped_seed{args.seed}'
    if args.round == 2:
        folder = BASE / 'results' / f'tabular_round2_seed{args.seed}'
    if args.tag:
        if not re.fullmatch(r'[A-Za-z0-9_-]+',args.tag):
            raise ValueError('Tag must contain only letters, digits, underscores or hyphens')
        folder=folder.with_name(folder.name+'_'+args.tag)
    if (folder/'freeze.json').exists():
        if (folder/'frozen_model.joblib').exists():
            print(f'Frozen experiment already exists: {folder}. Use --tag for a new run.',flush=True)
            return
        raise RuntimeError('Published freeze exists without ignored fitted models. Use --tag reproduction to rebuild without overwriting evidence.')
    folder.mkdir(parents=True, exist_ok=True)
    split = {'seed': args.seed, 'fit': fit_idx.tolist(), 'calibration': cal_idx.tolist(), 'development': dev_idx.tolist()}
    save_json(folder / 'split.json', split)
    rows, models, cal_scores, dev_scores = [], {}, {}, {}
    dev_all = np.concatenate([dev] + list(anomalies.values()))
    y = np.r_[np.zeros(len(dev)), np.ones(sum(len(v) for v in anomalies.values()))]
    candidates = specs()
    if args.round == 2:
        candidates += [{'kind':'gmm','scale':scale,'k':k} for scale in ['standard','robust','quantile'] for k in [10,20,40]]
        candidates += [{'kind':kind,'scale':scale,'latent':latent} for kind in ['denoising_ae','deep_svdd']
                       for scale in ['standard','robust'] for latent in [2,4]]
    for spec in candidates:
        name = f"{spec['kind']}_{spec['scale']}_k{spec.get('k',spec.get('latent'))}"
        t = time.perf_counter()
        if spec['kind'] in ['denoising_ae','deep_svdd']:
            from neural_detectors import NeuralVectorDetector
            model = NeuralVectorDetector(**spec, seed=args.seed).fit(fit)
        else:
            model = VectorDetector(**spec, seed=args.seed).fit(fit)
        s = model.score(dev_all)
        sc = model.score(cal)
        family_metrics = {}
        offset = len(dev)
        for family, samples in anomalies.items():
            sy = np.r_[np.zeros(len(dev)), np.ones(len(samples))]
            ss = np.r_[s[:len(dev)], s[offset:offset+len(samples)]]
            family_metrics[family] = metrics(sy, ss)
            offset += len(samples)
        objective = float(np.mean([v['auroc'] for v in family_metrics.values()]))
        rows.append({'name': name, 'spec': spec, 'synthetic_macro_auroc': objective,
                     'family_metrics': family_metrics, 'seconds': time.perf_counter()-t})
        models[name], cal_scores[name], dev_scores[name] = model, sc, s
        print(f'{name}: synthetic-validation macro AUROC={objective:.5f}', flush=True)
    # Fixed-family diversity ensemble, selected on synthetic validation only.
    ranked = sorted(rows, key=lambda r: (-r['synthetic_macro_auroc'], r['name']))
    diverse, seen = [], set()
    for row in ranked:
        if row['spec']['kind'] not in seen:
            seen.add(row['spec']['kind'])
            diverse.append(row['name'])
        if len(diverse) == 5:
            break
    ensemble_rows = []
    for count in [2, 3, 5]:
        members = diverse[:count]
        norm = ScoreNormalizer().fit(np.stack([dev_scores[n][:len(dev)] for n in members], axis=1))
        ss = norm.transform(np.stack([dev_scores[n] for n in members], axis=1)).mean(axis=1)
        fm = {}
        offset = len(dev)
        for family, samples in anomalies.items():
            fm[family] = metrics(np.r_[np.zeros(len(dev)), np.ones(len(samples))],
                                 np.r_[ss[:len(dev)], ss[offset:offset+len(samples)]])
            offset += len(samples)
        obj = float(np.mean([v['auroc'] for v in fm.values()]))
        ensemble_rows.append({'name': f'ensemble_top{count}_families', 'members': members,
                              'synthetic_macro_auroc': obj, 'family_metrics': fm})
    choice = sorted(ranked[:1] + ensemble_rows, key=lambda r: (-r['synthetic_macro_auroc'], r['name']))[0]
    member_names = choice.get('members', [choice['name']])
    normalizer = ScoreNormalizer().fit(np.stack([dev_scores[n][:len(dev)] for n in member_names], axis=1))
    final_cal = normalizer.transform(np.stack([cal_scores[n] for n in member_names], axis=1)).mean(axis=1)
    bundle = {'models': {n: models[n] for n in member_names}, 'normalizer': normalizer,
              'calibrator': NormalCalibrator().fit(final_cal), 'selection': choice,
              'seed': args.seed, 'split_hash': digest(split)}
    joblib.dump(bundle, folder / 'frozen_model.joblib')
    freeze = {'selection': choice, 'seed': args.seed, 'split_hash': digest(split),
              'selection_data': 'normal training data plus three training-derived synthetic anomaly families',
              'test_data_used': False, 'round':args.round, 'n_candidates': len(rows) + len(ensemble_rows),
              'split_policy': 'identical feature rows grouped; independent calibration reserved for final threshold',
              'implementation_sha256': digest({f.name: f.read_text(encoding='utf-8') for f in
                  [BASE/'scripts'/'run_tabular.py', BASE/'scripts'/'detectors.py', BASE/'scripts'/'common.py', BASE/'scripts'/'neural_detectors.py']})}
    freeze['freeze_hash'] = digest(freeze)
    save_json(folder / 'freeze.json', freeze)
    save_json(folder / 'validation_results.json', {'individual': ranked, 'ensembles': ensemble_rows})
    # Save all registered candidates to permit predeclared ablations, not test-driven selection.
    joblib.dump({'models': models, 'calibration_scores': cal_scores, 'split': split}, folder / 'registered_candidates.joblib', compress=3)
    record_event('tabular_selection_frozen', **freeze)
    print('FROZEN', json.dumps(freeze, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
