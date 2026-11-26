"""Registered follow-up: fixed normal-reference detectors with cross-fit p merging.

K=3 is primary; K=2,5 are ablations. Original development normals are never
fold training or calibration data. Test results never select a configuration.
"""
import argparse
import io
import json
import zipfile
from pathlib import Path
import joblib
import numpy as np
from common import BASE, ROOT, NormalCalibrator, ScoreNormalizer, digest, metrics, record_event, save_json
from detectors import VectorDetector
from patch_memory import PatchMemory, aggregate_patch_scores
from run_tabular import read_train, synthetic_sets


def grouped_folds(x, indices, k, seed=2026):
    """Assign identical normal vectors together; balance by distinct groups."""
    indices=np.asarray(indices,dtype=int)
    _, group=np.unique(x[indices],axis=0,return_inverse=True)
    order=np.random.default_rng(seed).permutation(group.max()+1)
    folds=[indices[np.isin(group,part)] for part in np.array_split(order,k)]
    assert sorted(np.concatenate(folds).tolist())==sorted(indices.tolist())
    return folds


def combine(p):
    p=np.asarray(p,dtype=float)
    if p.ndim!=2 or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('Expected finite fold p values in [0,1]')
    return np.minimum(1.,2*p.mean(axis=0))


def image_score(model, patches, indices):
    output=[]
    for start in range(0,len(indices),8):
        chunk=np.asarray(patches[indices[start:start+8]])
        output.append(aggregate_patch_scores(model.patch_distances(chunk),.01))
    return np.concatenate(output)


def describe(y, fold_scores, calibrators, normalizers):
    fold_scores=np.asarray(fold_scores)
    p=np.stack([c.p_values(s) for c,s in zip(calibrators,fold_scores)])
    rank_score=np.mean(np.stack([n.transform(s) for n,s in zip(normalizers,fold_scores)]),axis=0)
    safe=combine(p)
    naive=p.mean(axis=0)
    report={'safe_2mean_alpha005':metrics(y,rank_score,safe),
            'safe_2mean_alpha010':metrics(y,rank_score,safe,alpha=.10),
            'naive_mean_alpha005_no_general_validity':metrics(y,rank_score,naive),
            'ranking':'mean asinh fold score normalized by each fold normal calibration median/IQR',
            'p_value_ranking_auroc':metrics(y,-safe)['auroc']}
    return report,{'y':y,'score':rank_score,'pvalue':safe,'naive_pvalue':naive,'fold_scores':fold_scores,'fold_pvalues':p}


def plan(k):
    m=json.loads((BASE/'results'/'image_manifest.json').read_text())
    cache=BASE/'cache'/'wide_resnet50_2_448_d256'
    metadata=json.loads((cache/'metadata.json').read_text())
    assert metadata['manifest_digest']==digest(m)
    parts={}
    for domain in ['hazelnut','zipper']:
        s=json.loads((BASE/'results'/'images_wide_resnet50_2_448_seed2026'/domain/'split.json').read_text())
        core=np.array(s['fit']+s['calibration'],dtype=int)
        folds=np.array_split(np.random.default_rng(2026).permutation(core),k)
        parts[domain]={'core':core.tolist(),'calibration_folds':[a.tolist() for a in folds],
                       'development_normal':s['development_normal'],'development_abnormal':s['development_abnormal'],
                       'model':'ImageNet WRN50-2 448 patch kcenter 2048; top fraction 0.01; Euclidean k1'}
    x=read_train()
    s=json.loads((BASE/'results'/'tabular_round2_seed2026'/'split.json').read_text())
    core=np.array(s['fit']+s['calibration'],dtype=int)
    folds=grouped_folds(x,core,k)
    for name,kind,n in [('thyroid_knn','knn',1),('thyroid_gmm','gmm',10)]:
        parts[name]={'core':core.tolist(),'calibration_folds':[a.tolist() for a in folds],
                     'development_normal':s['development'],'kind':kind,'neighbors_or_components':n,
                     'model':f'{kind} standard k{n}; normal-only fixed configuration'}
    value={'k':k,'primary':k==3,'seed':2026,'domains':parts,'image_cache_metadata_digest':digest(metadata),
           'score_aggregation':'mean asinh score using per-fold calibration median/IQR',
           'decision':'min(1,2*mean(fold normal-tail p)); alpha 0.05 primary, 0.10 sensitivity',
           'source':'https://arxiv.org/abs/1212.4966',
           'conditions':'2mean merging requires valid component p values; normal exchangeability is an assumption, not verified by this benchmark. Grouped thyroid duplicates prevent claiming unconditional row-level coverage.',
           'status':'exploratory follow-up: original official test observed before this study; no test-based model/K selection',
           'implementation_hash':digest({f.name:f.read_text(encoding='utf-8') for f in [Path(__file__),BASE/'scripts'/'patch_memory.py',BASE/'scripts'/'detectors.py',BASE/'scripts'/'common.py']})}
    for part in parts.values():
        core=set(part['core']); dev=set(part['development_normal'])
        assert not core & dev
        assert sorted(sum(part['calibration_folds'],[]))==sorted(core)
    value['plan_hash']=digest(value)
    return value


def fit(folder, frozen):
    patches=np.load(BASE/'cache'/'wide_resnet50_2_448_d256'/'patches.npy',mmap_mode='r')
    table=read_train()
    all_reports={}
    for domain,part in frozen['domains'].items():
        target=folder/domain
        target.mkdir(parents=True,exist_ok=True)
        if (target/'freeze.json').exists():
            old=json.loads((target/'freeze.json').read_text())
            assert old['plan_hash']==frozen['plan_hash']
            if not (target/'models.joblib').exists():
                raise RuntimeError('Ignored models missing; preserve freeze and use a fresh experiment tag')
            all_reports[domain]=old['development']
            continue
        core=np.array(part['core'],dtype=int)
        dev=np.array(part['development_normal'],dtype=int)
        is_image=domain in ['hazelnut','zipper']
        if is_image:
            validation=np.r_[dev,part['development_abnormal']]
            y=np.r_[np.zeros(len(dev),dtype=int),np.ones(len(part['development_abnormal']),dtype=int)]
        else:
            synth=synthetic_sets(table[core],table[dev],2096)
            validation=np.concatenate([table[dev]]+list(synth.values()))
            y=np.r_[np.zeros(len(dev),dtype=int),np.ones(len(validation)-len(dev),dtype=int)]
        models=[]; calibrators=[]; normalizers=[]; dev_scores=[]; cal_counts=[]
        for fold,cal in enumerate(part['calibration_folds']):
            cal=np.array(cal,dtype=int)
            train=core[~np.isin(core,cal)]
            assert not set(cal)&set(train) and not set(train)&set(dev)
            if is_image:
                model=PatchMemory(memory_size=2048,seed=2026+fold,selection='kcenter').fit(np.asarray(patches[train]))
                sc=image_score(model,patches,cal)
                sv=image_score(model,patches,validation)
            else:
                assert not set(map(tuple,table[cal])) & set(map(tuple,table[train]))
                model=VectorDetector(part['kind'],scale='standard',k=part['neighbors_or_components'],seed=2026+fold).fit(table[train])
                sc=model.score(table[cal]); sv=model.score(validation)
            models.append(model); calibrators.append(NormalCalibrator().fit(sc))
            normalizers.append(ScoreNormalizer().fit(sc)); dev_scores.append(sv); cal_counts.append(len(cal))
            print(json.dumps({'domain':domain,'k':frozen['k'],'fold':fold,'fit':len(train),'calibration':len(cal)}),flush=True)
        report,predictions=describe(y,dev_scores,calibrators,normalizers)
        minimum=float(min(1.,2*np.mean([1/(n+1) for n in cal_counts])))
        report.update({'calibration_counts':cal_counts,'minimum_possible_merged_p':minimum,
                       'detection_possible_at_alpha005':minimum<=.05,
                       'development_data':'reserved train normals + labelled train image anomalies / three train-derived synthetic table families'})
        joblib.dump({'models':models,'calibrators':calibrators,'normalizers':normalizers},target/'models.joblib',compress=3)
        np.savez_compressed(target/'development_predictions.npz',**predictions)
        freeze={'domain':domain,'plan_hash':frozen['plan_hash'],'development':report,'test_used_for_selection':False}
        freeze['freeze_hash']=digest(freeze)
        save_json(target/'freeze.json',freeze)
        all_reports[domain]=report
    save_json(folder/'development_summary.json',all_reports)


def evaluate(folder,frozen):
    patches=np.load(BASE/'cache'/'wide_resnet50_2_448_d256'/'patches.npy',mmap_mode='r')
    manifest=json.loads((BASE/'results'/'image_manifest.json').read_text())
    with zipfile.ZipFile(ROOT/'thyroid.zip') as archive:
        table=np.genfromtxt(io.BytesIO(archive.read('thyroid/test-set.csv')),delimiter=',',skip_header=1)
    results={}
    for domain in frozen['domains']:
        target=folder/domain
        freeze=json.loads((target/'freeze.json').read_text())
        assert freeze['plan_hash']==frozen['plan_hash']
        if (target/'holdout_results.json').exists():
            result=json.loads((target/'holdout_results.json').read_text())
            assert result['freeze_hash']==freeze['freeze_hash']
            results[domain]=result
            continue
        bundle=joblib.load(target/'models.joblib')
        if domain in ['hazelnut','zipper']:
            indices=np.array([i for i,r in enumerate(manifest) if r['domain']==domain and r['split']=='test'])
            y=np.array([manifest[i]['label'] for i in indices])
            scores=[image_score(model,patches,indices) for model in bundle['models']]
        else:
            indices=np.arange(len(table)); y=table[:,6].astype(int)
            scores=[model.score(table[:,:6]) for model in bundle['models']]
        result,predictions=describe(y,scores,bundle['calibrators'],bundle['normalizers'])
        result.update({'freeze_hash':freeze['freeze_hash'],'plan_hash':frozen['plan_hash'],'follow_up':True})
        np.savez_compressed(target/'holdout_predictions.npz',indices=indices,**predictions)
        save_json(target/'holdout_results.json',result)
        results[domain]=result
        print(domain,json.dumps(result['safe_2mean_alpha005']),flush=True)
    for variant,table_name in [('shared_nearest_neighbor','thyroid_knn'),('gmm_expert_ablation','thyroid_gmm')]:
        names=['hazelnut','zipper',table_name]
        results[variant]={'macro_'+key:float(np.mean([results[n]['safe_2mean_alpha005'][key] for n in names]))
                          for key in ['auroc','average_precision','f1','balanced_accuracy']}
    save_json(folder/'holdout_summary.json',results)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--k',type=int,choices=[2,3,5],default=3)
    parser.add_argument('--stage',choices=['prepare','fit','holdout'],default='prepare')
    args=parser.parse_args()
    folder=BASE/'results'/f'crossfit_wrn448_k{args.k}_seed2026'
    path=folder/'plan.json'
    value=plan(args.k)
    if path.exists():
        frozen=json.loads(path.read_text())
        assert frozen['plan_hash']==value['plan_hash'],'Implementation/protocol changed; do not overwrite existing study'
    else:
        save_json(path,value); frozen=value
        record_event('crossfit_plan_frozen',k=args.k,plan_hash=value['plan_hash'],follow_up=True)
    if args.stage=='fit':
        fit(folder,frozen)
    elif args.stage=='holdout':
        evaluate(folder,frozen)
    else:
        print(json.dumps({'folder':str(folder),'hash':value['plan_hash']}),flush=True)


if __name__=='__main__':
    main()
