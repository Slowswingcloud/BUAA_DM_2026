"""Image development with explicit normal-only and labelled-validation tracks."""
import argparse
import json
import re
import time
import numpy as np
import joblib
from sklearn.decomposition import PCA
from common import BASE, metrics, save_json, digest, record_event, NormalCalibrator, ScoreNormalizer
from detectors import VectorDetector
from patch_memory import PatchMemory, aggregate_patch_scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--backbone', default='resnet18')
    p.add_argument('--size', type=int, default=224)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--tag',default='',help='Fresh experiment suffix, e.g. reproduction')
    args = p.parse_args()
    cache = BASE/'cache'/f'{args.backbone}_{args.size}_d256'
    meta = json.loads((cache/'metadata.json').read_text())
    manifest = json.loads((BASE/'results'/'image_manifest.json').read_text())
    assert meta['ids'] == [r['id'] for r in manifest]
    assert meta['manifest_digest'] == digest(manifest), 'Dataset changed: rebuild the fixed feature cache.'
    patches = np.load(cache/'patches.npy', mmap_mode='r')
    global_features = np.load(cache/'global.npy', mmap_mode='r')
    results_folder = BASE/'results'/f'images_{args.backbone}_{args.size}_seed{args.seed}'
    if args.tag:
        if not re.fullmatch(r'[A-Za-z0-9_-]+',args.tag):
            raise ValueError('Tag must contain only letters, digits, underscores or hyphens')
        results_folder=results_folder.with_name(results_folder.name+'_'+args.tag)
    all_results = {}
    for domain in ['hazelnut', 'zipper']:
        t = time.perf_counter()
        normal = np.array([i for i,r in enumerate(manifest) if r['domain']==domain and r['split']=='train' and r['label']==0])
        bad = np.array([i for i,r in enumerate(manifest) if r['domain']==domain and r['split']=='train' and r['label']==1])
        normal = np.random.default_rng(args.seed).permutation(normal)
        fit, cal, dev = normal[:140], normal[140:170], normal[170:]
        val = np.r_[dev, bad]
        y_val = np.r_[np.zeros(len(dev)), np.ones(len(bad))]
        folder = results_folder/domain
        if (folder/'freeze.json').exists():
            if not (folder/'frozen_models.joblib').exists():
                raise RuntimeError('Published freeze exists without ignored fitted models. Use --tag reproduction.')
            saved=json.loads((folder/'freeze.json').read_text())
            all_results[domain]={'selected':saved['selected_labelled_validation'],'normal_only':saved['normal_only'],
                                 'best_validation':saved['validation_results'][0]}
            print(f'Frozen experiment already exists: {folder}',flush=True)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        split = {'fit': fit.tolist(), 'calibration': cal.tolist(), 'development_normal': dev.tolist(), 'development_abnormal': bad.tolist(), 'seed':args.seed}
        save_json(folder/'split.json', split)
        # Global features use train-fit PCA to make statistical methods feasible.
        pca = PCA(n_components=32, svd_solver='randomized', random_state=args.seed).fit(global_features[fit])
        z_fit, z_cal, z_val = [pca.transform(global_features[idx]) for idx in [fit, cal, val]]
        scores_cal, scores_val, models, rows = {}, {}, {}, []
        for kind, k in [('knn',5), ('density_knn',10), ('lof',10), ('iforest',10), ('ocsvm',10), ('mahalanobis',10), ('gmm',3)]:
            model = VectorDetector(kind=kind, k=k, seed=args.seed).fit(z_fit)
            name = 'global_'+kind
            scores_cal[name], scores_val[name] = model.score(z_cal), model.score(z_val)
            models[name] = {'type':'global', 'pca':pca, 'model':model}
            rows.append({'name':name, 'validation':metrics(y_val,scores_val[name])})
        # Two independently registered memories test random versus covering selection.
        for selection in ['random', 'kcenter']:
            memory = PatchMemory(memory_size=2048, seed=args.seed, selection=selection).fit(np.asarray(patches[fit]))
            cal_patches = memory.patch_distances(np.asarray(patches[cal]))
            val_patches = memory.patch_distances(np.asarray(patches[val]))
            for fraction in [0., .01, .05, .10]:
                name = f'patch_{selection}_top{fraction:g}'
                scores_cal[name] = aggregate_patch_scores(cal_patches, fraction)
                scores_val[name] = aggregate_patch_scores(val_patches, fraction)
                models[name] = {'type':'patch', 'memory':memory, 'top_fraction':fraction}
                rows.append({'name':name,'validation':metrics(y_val,scores_val[name])})
            print(f'{domain}: {selection} memory completed in {time.perf_counter()-t:.1f}s', flush=True)
        # The normal-only baseline is predeclared, not selected with labelled anomalies.
        normal_only_name = 'patch_kcenter_top0.01'
        ranked = sorted(rows, key=lambda r:(-r['validation']['auroc'],-r['validation']['average_precision'],r['name']))
        # Predeclared local+global combinations; normalization uses dev normals, not calibration.
        combinations = []
        top_patch = next(r['name'] for r in ranked if r['name'].startswith('patch_'))
        top_global = next(r['name'] for r in ranked if r['name'].startswith('global_'))
        for weight in [.25,.5,.75]:
            members = [top_patch,top_global]
            norm = ScoreNormalizer().fit(np.stack([scores_val[n][:len(dev)] for n in members],axis=1))
            weights = np.array([weight,1-weight])
            s_val = norm.transform(np.stack([scores_val[n] for n in members],axis=1)) @ weights
            s_cal = norm.transform(np.stack([scores_cal[n] for n in members],axis=1)) @ weights
            name = f'fusion_local_weight{weight}'
            scores_cal[name],scores_val[name] = s_cal,s_val
            models[name] = {'type':'fusion','members':members,'normalizer':norm,'weights':weights}
            combinations.append({'name':name,'validation':metrics(y_val,s_val)})
        ranked = sorted(rows+combinations,key=lambda r:(-r['validation']['auroc'],-r['validation']['average_precision'],r['name']))
        chosen = ranked[0]['name']
        bundle = {'models':models,'selected_labelled_validation':chosen,'normal_only':normal_only_name,
                  'calibrators':{name:NormalCalibrator().fit(s) for name,s in scores_cal.items()},
                  'cache_metadata':meta,'split':split}
        joblib.dump(bundle,folder/'frozen_models.joblib',compress=3)
        freeze = {'domain':domain,'backbone':args.backbone,'image_size':args.size,'seed':args.seed,
                  'selected_labelled_validation':chosen,'normal_only':normal_only_name,
                  'validation_results':ranked,'selection_uses_train_abnormal_labels':True,'test_data_used':False,
                  'split_hash':digest(split),'seconds':time.perf_counter()-t,
                  'implementation_sha256':digest({f.name:f.read_text(encoding='utf-8') for f in
                       [BASE/'scripts'/'run_images.py',BASE/'scripts'/'patch_memory.py',BASE/'scripts'/'detectors.py']})}
        freeze['freeze_hash'] = digest(freeze)
        save_json(folder/'freeze.json',freeze)
        np.savez_compressed(folder/'development_scores.npz',y=y_val,**scores_val)
        all_results[domain] = {'selected':chosen,'normal_only':normal_only_name,'best_validation':ranked[0]}
        record_event('image_selection_frozen',domain=domain,freeze_hash=freeze['freeze_hash'],selected=chosen,test_data_used=False)
        print(domain,json.dumps(all_results[domain]),flush=True)
    save_json(results_folder/'summary.json',all_results)


if __name__ == '__main__':
    main()
