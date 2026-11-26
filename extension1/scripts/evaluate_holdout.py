"""One-time official holdout evaluation of explicitly frozen experiment folders.

Results do not select models. Selection names are read from prior freeze records.
Reruns resume existing identical freezes rather than silently replacing results.
"""
import argparse
import io
import json
import time
import zipfile
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from common import BASE, ROOT, metrics, save_json, digest, record_event, NormalCalibrator
from patch_memory import aggregate_patch_scores


def bootstrap_auc(y, scores, seed=2026, n_boot=1000):
    rng = np.random.default_rng(seed)
    i0, i1 = np.flatnonzero(y==0), np.flatnonzero(y==1)
    values = []
    for _ in range(n_boot):
        idx = np.r_[rng.choice(i0,len(i0),replace=True),rng.choice(i1,len(i1),replace=True)]
        values.append(roc_auc_score(y[idx],scores[idx]))
    return {'method':'stratified empirical test-sample bootstrap; conditional on frozen model',
            'replicates':n_boot,'auroc_95_percentile_interval':np.quantile(values,[.025,.975]).tolist()}


def evaluate_tabular(folder):
    frozen = joblib.load(folder/'frozen_model.joblib')
    candidates = joblib.load(folder/'registered_candidates.joblib')
    with zipfile.ZipFile(ROOT/'thyroid.zip') as z:
        test = np.genfromtxt(io.BytesIO(z.read('thyroid/test-set.csv')),delimiter=',',skip_header=1)
        train = np.genfromtxt(io.BytesIO(z.read('thyroid/train-set.csv')),delimiter=',',skip_header=1)
    x, y = test[:,:6],test[:,6].astype(int)
    training_vectors = set(map(tuple,train))
    clean_mask = np.array([tuple(row) not in training_vectors for row in x])
    raw = {}
    results = {}
    for name,model in candidates['models'].items():
        s = model.score(x)
        c = NormalCalibrator().fit(candidates['calibration_scores'][name])
        pv = c.p_values(s)
        raw[name] = s
        results[name] = {'official':metrics(y,s,pv),
                         'without_train_overlap':metrics(y[clean_mask],s[clean_mask],pv[clean_mask])}
    selected_names = list(frozen['models'])
    selected = frozen['normalizer'].transform(np.stack([raw[n] for n in selected_names],axis=1)).mean(axis=1)
    pv = frozen['calibrator'].p_values(selected)
    selected_metrics = {'name':frozen['selection']['name'],'members':selected_names,
                        'official':metrics(y,selected,pv),
                        'alpha_010':metrics(y,selected,pv,alpha=.10),
                        'without_train_overlap':metrics(y[clean_mask],selected[clean_mask],pv[clean_mask]),
                        'uncertainty':bootstrap_auc(y,selected)}
    np.savez_compressed(folder/'holdout_predictions.npz',y=y,selected_score=selected,
                        selected_pvalue=pv,without_train_overlap=clean_mask,**raw)
    return {'domain':'thyroid','selected':selected_metrics,'registered_individual_ablations':results,
            'test_overlap_rows_removed_in_sensitivity':int((~clean_mask).sum()),
            'selection_policy':'read frozen training-synthetic-validation choice; no test-driven selection'}


def evaluate_images(folder):
    bundle = joblib.load(folder/'frozen_models.joblib')
    meta = bundle['cache_metadata']
    cache = BASE/'cache'/f"{meta['backbone']}_{meta['image_size']}_d256"
    manifest = json.loads((BASE/'results'/'image_manifest.json').read_text())
    if meta['manifest_digest'] != digest(manifest):
        raise RuntimeError('Dataset manifest changed')
    domain = folder.name
    indices = np.array([i for i,r in enumerate(manifest) if r['domain']==domain and r['split']=='test'])
    y = np.array([manifest[i]['label'] for i in indices])
    global_features = np.load(cache/'global.npy',mmap_mode='r')[indices]
    patches = np.load(cache/'patches.npy',mmap_mode='r')[indices]
    scores, patch_cache = {}, {}
    for name,model in bundle['models'].items():
        if model['type']=='global':
            scores[name] = model['model'].score(model['pca'].transform(global_features))
        elif model['type']=='patch':
            key = id(model['memory'])
            if key not in patch_cache:
                patch_cache[key] = model['memory'].patch_distances(patches)
            scores[name] = aggregate_patch_scores(patch_cache[key],model['top_fraction'])
    for name,model in bundle['models'].items():
        if model['type']=='fusion':
            s = np.stack([scores[n] for n in model['members']],axis=1)
            scores[name] = model['normalizer'].transform(s) @ model['weights']
    results = {name:metrics(y,s,bundle['calibrators'][name].p_values(s)) for name,s in scores.items()}
    selected = bundle['selected_labelled_validation']
    normal = bundle['normal_only']
    np.savez_compressed(folder/'holdout_predictions.npz',y=y,ids=np.array([manifest[i]['id'] for i in indices]),
                        selected_pvalue=bundle['calibrators'][selected].p_values(scores[selected]),**scores)
    return {'domain':domain,'backbone':meta['backbone'],'image_size':meta['image_size'],
            'normal_only':{'name':normal,'official':results[normal]},
            'selected_labelled_validation':{'name':selected,'official':results[selected],
                'alpha_010':metrics(y,scores[selected],bundle['calibrators'][selected].p_values(scores[selected]),alpha=.10),
                'uncertainty':bootstrap_auc(y,scores[selected])},
            'registered_ablations':results,
            'selection_policy':'read frozen image training-labelled-validation choice; no test-driven selection'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--folders',nargs='+',required=True,help='Names under extension1/results, image names include /hazelnut or /zipper')
    args = p.parse_args()
    for name in args.folders:
        folder = (BASE/'results'/name).resolve()
        if not folder.is_relative_to((BASE/'results').resolve()):
            raise ValueError('Folder must be under project results')
        freeze = json.loads((folder/'freeze.json').read_text())
        output = folder/'holdout_results.json'
        if output.exists():
            saved = json.loads(output.read_text())
            if saved['freeze_hash'] != freeze['freeze_hash']:
                raise RuntimeError('Holdout already observed for a different freeze; use a new named experiment and document exploration')
            print('Already evaluated identical freeze:',name,flush=True)
            continue
        start = time.perf_counter()
        record_event('official_holdout_opened',experiment=name,freeze_hash=freeze['freeze_hash'])
        result = evaluate_tabular(folder) if (folder/'frozen_model.joblib').exists() else evaluate_images(folder)
        result.update({'freeze_hash':freeze['freeze_hash'],'evaluation_seconds':time.perf_counter()-start,
                       'evaluation_code_hash':digest(Path(__file__).read_text(encoding='utf-8'))})
        save_json(output,result)
        print(name,json.dumps({k:v for k,v in result.items() if k not in ['registered_individual_ablations','registered_ablations']},ensure_ascii=False),flush=True)
        record_event('official_holdout_evaluated',experiment=name,freeze_hash=freeze['freeze_hash'],domain=result['domain'])


if __name__ == '__main__':
    main()
