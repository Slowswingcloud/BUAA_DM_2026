"""Freeze and evaluate equal-reference numeric baselines and a size ablation."""
import argparse
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from common import BASE,ROOT,digest,save_json,record_event,NormalCalibrator,metrics
from run_tabular import read_train,synthetic_sets
from shared_reference_numeric import SharedReferenceNumeric
from compare_frontier import paired

FOLDER=BASE/'results'/'same32_numeric_reference'
KINDS=['knn1','knn5','knn10','density5','lof10','mahalanobis']


def make_plan():
    source=json.loads((BASE/'results/deepseek_pro_batch20_complete/frozen_plan.json').read_text(encoding='utf-8'))
    split=json.loads((BASE/'results/tabular_round2_seed2026/split.json').read_text(encoding='utf-8'))
    refs=source['table_reference_train_rows'];assert len(refs)==32 and set(refs)<=set(split['fit'])
    assert not set(refs)&set(split['calibration'])
    rest=[int(i) for i in np.random.default_rng(2026).permutation(split['fit']) if i not in refs]
    ordered=refs+rest
    sizes=[32,64,128,256,512,1024,len(ordered)]
    value={'source_api_plan_hash':source['plan_hash'],'primary':'knn1_rounded3_n32',
        'kinds':KINDS,'reference_train_rows':refs,'mean':source['table_mean'],'scale':source['table_scale'],
        'normal_calibration':split['calibration'],'development_normal':split['development'],
        'input_precision':['rounded3','full_float'],'rounding_policy':'API prompt standardization then np.round(z,3); full_float sensitivity only',
        'reference_size_ablation':{'kind':'knn1','precision':'rounded3','ordered_fit_rows':ordered,'sizes':sizes,'ordering_seed':2026},
        'calibration':'same282 normal training rows as both APIs; alpha.05 primary,.10 sensitivity',
        'selection':'no new selection; primary1NN transferred from existing default, all6 detectors and2 precisions reported; no test winner promoted',
        'development':'only report diagnostics with three original synthetic families, seed2096; no selection',
        'information_budget':'32 same known-normal reference rows plus identical frozen preprocessing statistics; local does not access other normal rows for fitting except size ablation. API is pretrained, local estimators are not.',
        'study_status':'exploratory after official outcomes observed; not new independent validation',
        'code_hash':digest({p.name:p.read_text(encoding='utf-8') for p in [Path(__file__),BASE/'scripts/shared_reference_numeric.py']}),
        'dataset_sha256':__import__('hashlib').sha256((ROOT/'thyroid.zip').read_bytes()).hexdigest()}
    value['plan_hash']=digest(value);return value


def transform(x,plan,precision):
    z=(np.asarray(x)-np.array(plan['mean']))/np.array(plan['scale'])
    return np.round(z,3) if precision=='rounded3' else z


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','evaluate'],default='prepare');args=parser.parse_args()
    FOLDER.mkdir(parents=True,exist_ok=True);path=FOLDER/'frozen_plan.json';candidate=make_plan()
    if path.exists():
        plan=json.loads(path.read_text(encoding='utf-8'));assert plan['plan_hash']==candidate['plan_hash']
    else:plan=candidate;save_json(path,plan);record_event('same32_numeric_plan_frozen',plan_hash=plan['plan_hash'])
    if args.stage=='prepare':print(json.dumps({'plan_hash':plan['plan_hash'],'primary':plan['primary'],'reference_count':32,'calibration':len(plan['normal_calibration']),'configurations':12,'additional_knn_curve_sizes':plan['reference_size_ablation']['sizes']}),flush=True);return
    if (FOLDER/'comparison_results.json').exists():raise RuntimeError('Frozen completed study exists; do not overwrite')
    train=read_train();refs=plan['reference_train_rows'];cal_ids=plan['normal_calibration'];dev_ids=plan['development_normal']
    assert len(set(map(tuple,train[refs]))&set(map(tuple,train[cal_ids])))==0
    with zipfile.ZipFile(ROOT/'thyroid.zip') as archive:
        test=np.genfromtxt(io.BytesIO(archive.read('thyroid/test-set.csv')),delimiter=',',skip_header=1,usecols=range(6))
    split=json.loads((BASE/'results/tabular_round2_seed2026/split.json').read_text(encoding='utf-8'))
    generated=synthetic_sets(train[split['fit']],train[dev_ids],2096)
    dev=np.concatenate([train[dev_ids]]+list(generated.values()))
    dev_y=np.r_[np.zeros(len(dev_ids)),np.ones(sum(len(a) for a in generated.values()))].astype(int)
    predictions={};development={};curve={}
    for precision in plan['input_precision']:
        fit=transform(train[refs],plan,precision);cal=transform(train[cal_ids],plan,precision)
        query=transform(test,plan,precision);dv=transform(dev,plan,precision)
        for kind in KINDS:
            name=f'{kind}_{precision}_n32';model=SharedReferenceNumeric(kind).fit(fit)
            sc=model.score(cal);s=model.score(query);ds=model.score(dv)
            calibrator=NormalCalibrator().fit(sc);p=calibrator.p_values(s)
            predictions[name]=(s,p,sc)
            development[name]=metrics(dev_y,ds,calibrator.p_values(ds))
    for n in plan['reference_size_ablation']['sizes']:
        model=SharedReferenceNumeric('knn1').fit(transform(train[plan['reference_size_ablation']['ordered_fit_rows'][:n]],plan,'rounded3'))
        sc=model.score(transform(train[cal_ids],plan,'rounded3'));s=model.score(transform(test,plan,'rounded3'))
        curve[n]=(s,NormalCalibrator().fit(sc).p_values(s),sc)
    # Labels are opened only after all frozen score vectors have been computed.
    with zipfile.ZipFile(ROOT/'thyroid.zip') as archive:
        y=np.genfromtxt(io.BytesIO(archive.read('thyroid/test-set.csv')),delimiter=',',skip_header=1,usecols=6).astype(int)
    results={};curve_results={};indices=np.arange(len(y));assert len(y)==1933
    for name,(s,p,sc) in predictions.items():
        results[name]={'alpha005':metrics(y,s,p),'alpha010':metrics(y,s,p,alpha=.10),'development':development[name]}
        np.savez_compressed(FOLDER/f'{name}_predictions.npz',indices=indices,y=y,score=s,pvalue=p,calibration_score=sc)
    for n,(s,p,sc) in curve.items():
        curve_results[str(n)]=metrics(y,s,p)
        np.savez_compressed(FOLDER/f'knn_curve_n{n}_predictions.npz',indices=indices,y=y,score=s,pvalue=p,calibration_score=sc)
    assert np.array_equal(predictions[plan['primary']][0],curve[32][0])
    api={};comparisons={};names=['auroc','average_precision','f1','balanced_accuracy']
    s,p,_=predictions[plan['primary']];primary=results[plan['primary']]['alpha005']
    for model in ['pro','flash']:
        folder=BASE/'results'/f'deepseek_{model}_batch20_complete';report=json.loads((folder/'comparison_results.json').read_text(encoding='utf-8'));assert report['full_coverage']
        data=np.load(folder/'holdout_predictions.npz');assert np.array_equal(indices,data['indices']) and np.array_equal(y,data['y'])
        api[model]=metrics(y,data['score'],data['pvalue'])
        boot=paired(y,s,data['score'],p<=.05,data['pvalue']<=.05,2026)
        comparisons[model]={name:{'point':primary[name]-api[model][name],'ci95':np.quantile(boot[:,j],[.025,.975]).tolist()} for j,name in enumerate(names)}
    output={'plan_hash':plan['plan_hash'],'primary':plan['primary'],'results':results,'reference_size_curve':curve_results,
        'api':api,'paired_primary_minus_api':comparisons,'matched_test_samples':len(y),
        'limits':['Same32 reference values and precision, same preprocessing statistics and282 normal calibration; no architecture-only causal claim.',
                  'API models have external pretraining; six-dimensional anonymous numeric records provide no medical semantics.',
                  '1000 paired class-stratified bootstrap, conditional on frozen training/calibration and batch answers; excludes batch-composition uncertainty and exploration.',
                  'Expanded-reference curve is a separate information-budget ablation; do not call it matched32.']}
    save_json(FOLDER/'comparison_results.json',output);record_event('same32_numeric_complete',primary=primary,plan_hash=plan['plan_hash'])
    print(json.dumps({'primary':primary,'api':api,'reference_size_curve':curve_results}),flush=True)


if __name__=='__main__':main()
