"""DINO/WRN feature ablation; choose one image recipe on TRAIN development only."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from common import BASE,NormalCalibrator,ScoreNormalizer,digest,record_event,save_json
from patch_memory import PatchMemory
from run_crossfit import image_score,describe

SOURCE=BASE/'results'/'crossfit_wrn448_k3_seed2026'
FOLDER=BASE/'results'/'images_dino_crossfit448_seed2026'
CANDIDATES=['wrn_baseline','dino','fusion_wrn0.25','fusion_wrn0.5','fusion_wrn0.75']


def combine_features(raw,name,normalizer):
    if name=='wrn_baseline':return raw[:,0]
    if name=='dino':return raw[:,1]
    weight=float(name.split('wrn')[1])
    return normalizer.transform(raw)@np.array([weight,1-weight])


def plan():
    source=json.loads((SOURCE/'plan.json').read_text())
    meta=json.loads((BASE/'cache'/'dinov2_small_448_d384'/'metadata.json').read_text())
    manifest=json.loads((BASE/'results'/'image_manifest.json').read_text())
    assert meta['manifest_digest']==digest(manifest)
    value={'source_plan_hash':source['plan_hash'],'dino_metadata_digest':digest(meta),'candidates':CANDIDATES,
           'k':3,'seed':2026,'same_folds_as_wrn':True,'patch_memory':'2048 kcenter; nearest neighbour; top fraction .01',
           'selection':'single common image recipe by mean train-development balanced accuracy over two image domains; ties retain registered candidate order',
           'fusion_normalization':'asinh using reserved development NORMAL median/IQR; fold calibration remains separate from this normalization',
           'decision':'2mean fold p values; alpha.05; same original table k3 knn unchanged',
           'selection_uses_train_image_anomaly_labels':True,'test_used_for_selection':False,
           'status':'exploratory after WRN crossfit official test observed; no independent test claim',
           'implementation_hash':digest(Path(__file__).read_text(encoding='utf-8'))}
    value['plan_hash']=digest(value)
    return value,source


def fit(value,source):
    if (FOLDER/'freeze.json').exists():
        assert json.loads((FOLDER/'freeze.json').read_text())['plan_hash']==value['plan_hash'];return
    dino=np.load(BASE/'cache'/'dinov2_small_448_d384'/'patches.npy',mmap_mode='r')
    wrn=np.load(BASE/'cache'/'wide_resnet50_2_448_d256'/'patches.npy',mmap_mode='r')
    reports={}
    for domain in ['hazelnut','zipper']:
        target=FOLDER/domain;target.mkdir(parents=True,exist_ok=True)
        part=source['domains'][domain]
        original=joblib.load(SOURCE/domain/'models.joblib')
        original_dev=np.load(SOURCE/domain/'development_predictions.npz')
        core=np.array(part['core'],dtype=int)
        dev=np.array(part['development_normal'],dtype=int)
        validation=np.r_[dev,part['development_abnormal']]
        y=original_dev['y']
        folds=[]
        collected={name:{'scores':[],'calibrators':[],'normalizers':[]} for name in CANDIDATES}
        for fold,cal in enumerate(part['calibration_folds']):
            cal=np.array(cal,dtype=int);train=core[~np.isin(core,cal)]
            model=PatchMemory(memory_size=2048,seed=2026+fold,selection='kcenter').fit(np.asarray(dino[train]))
            dc=image_score(model,dino,cal);dv=image_score(model,dino,validation)
            wc=image_score(original['models'][fold],wrn,cal);wv=original_dev['fold_scores'][fold]
            cal_raw=np.stack([wc,dc],axis=1);dev_raw=np.stack([wv,dv],axis=1)
            norm=ScoreNormalizer().fit(dev_raw[:len(dev)])
            info={'memory':model,'feature_normalizer':norm,'calibration_raw':cal_raw,'calibration_indices':cal.tolist(),
                  'calibrators':{},'normalizers':{}}
            for name in CANDIDATES:
                sc=combine_features(cal_raw,name,norm);sv=combine_features(dev_raw,name,norm)
                calibrator=NormalCalibrator().fit(sc);rank_norm=ScoreNormalizer().fit(sc)
                info['calibrators'][name]=calibrator;info['normalizers'][name]=rank_norm
                collected[name]['scores'].append(sv)
                collected[name]['calibrators'].append(calibrator);collected[name]['normalizers'].append(rank_norm)
            folds.append(info)
            print(json.dumps({'domain':domain,'dino_fold':fold,'train':len(train),'cal':len(cal)}),flush=True)
        joblib.dump({'folds':folds,'plan_hash':value['plan_hash']},target/'models.joblib',compress=3)
        reports[domain]={}
        for name,parts in collected.items():
            report,predictions=describe(y,parts['scores'],parts['calibrators'],parts['normalizers'])
            reports[domain][name]=report
            np.savez_compressed(target/f'{name}_development.npz',**predictions)
            if name=='wrn_baseline':
                assert np.allclose(predictions['score'],original_dev['score'],rtol=1e-6,atol=1e-6)
                assert np.array_equal(predictions['pvalue'],original_dev['pvalue'])
    objective={name:float(np.mean([reports[d][name]['safe_2mean_alpha005']['balanced_accuracy'] for d in ['hazelnut','zipper']])) for name in CANDIDATES}
    selected=max(CANDIDATES,key=lambda name:objective[name])
    freeze={'plan_hash':value['plan_hash'],'selected':selected,'development_objective':objective,
            'development_results':reports,'test_used_for_selection':False}
    freeze['freeze_hash']=digest(freeze)
    save_json(FOLDER/'freeze.json',freeze)
    record_event('dino_image_recipe_frozen',selected=selected,freeze_hash=freeze['freeze_hash'])
    print(json.dumps({'selected':selected,'development_balanced_accuracy':objective}),flush=True)


def evaluate(value):
    frozen=json.loads((FOLDER/'freeze.json').read_text());assert frozen['plan_hash']==value['plan_hash']
    path=FOLDER/'holdout_results.json'
    if path.exists():assert json.loads(path.read_text())['freeze_hash']==frozen['freeze_hash'];return
    dino=np.load(BASE/'cache'/'dinov2_small_448_d384'/'patches.npy',mmap_mode='r')
    results={name:{} for name in CANDIDATES}
    table=json.loads((SOURCE/'thyroid_knn'/'holdout_results.json').read_text())['safe_2mean_alpha005']
    for domain in ['hazelnut','zipper']:
        target=FOLDER/domain
        original=np.load(SOURCE/domain/'holdout_predictions.npz')
        bundle=joblib.load(target/'models.joblib');assert bundle['plan_hash']==value['plan_hash']
        ds=[image_score(fold['memory'],dino,original['indices']) for fold in bundle['folds']]
        for name in CANDIDATES:
            ss=[combine_features(np.stack([original['fold_scores'][i],ds[i]],axis=1),name,fold['feature_normalizer']) for i,fold in enumerate(bundle['folds'])]
            report,predictions=describe(original['y'],ss,[f['calibrators'][name] for f in bundle['folds']],[f['normalizers'][name] for f in bundle['folds']])
            results[name][domain]=report['safe_2mean_alpha005']
            np.savez_compressed(target/f'{name}_holdout.npz',indices=original['indices'],**predictions)
            if name=='wrn_baseline':
                assert np.allclose(predictions['score'],original['score'],rtol=1e-6,atol=1e-6)
                assert np.array_equal(predictions['pvalue'],original['pvalue'])
        print(domain,json.dumps({n:r[domain]['f1'] for n,r in results.items()}),flush=True)
    for name in CANDIDATES:
        results[name]['thyroid']=table
        results[name]['macro']={key:float(np.mean([results[name][d][key] for d in ['hazelnut','zipper','thyroid']])) for key in ['auroc','average_precision','f1','balanced_accuracy']}
    output={'plan_hash':value['plan_hash'],'freeze_hash':frozen['freeze_hash'],'selected':frozen['selected'],
            'results':results,'test_based_selection':False,'follow_up':True}
    save_json(path,output)
    print(json.dumps({'selected':frozen['selected'],'macro':{n:r['macro'] for n,r in results.items()}}),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','fit','holdout'],default='prepare')
    args=parser.parse_args();value,source=plan();path=FOLDER/'plan.json'
    if path.exists():assert json.loads(path.read_text())['plan_hash']==value['plan_hash']
    else:save_json(path,value)
    if args.stage=='fit':fit(value,source)
    elif args.stage=='holdout':evaluate(value)
    else:print(json.dumps({'plan_hash':value['plan_hash']}),flush=True)


if __name__=='__main__':main()
