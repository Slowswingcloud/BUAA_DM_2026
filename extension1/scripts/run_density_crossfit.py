"""Train-only multi-split selection of cross-fit tabular normality experts.

Three independent grouped development splits, three normal calibration folds
per split. Main selection uses mean synthetic-family balanced accuracy.
Other registered selectors are ablations, never selected by official results.
"""
import argparse
import io
import json
import zipfile
from pathlib import Path
import joblib
import numpy as np
from common import BASE,ROOT,NormalCalibrator,ScoreNormalizer,digest,metrics,grouped_normal_split,record_event,save_json
from detectors import VectorDetector
from density_detectors import DensityDetector
from run_crossfit import grouped_folds,combine
from run_tabular import read_train,synthetic_sets

FOLDER=BASE/'results'/'density_crossfit_multisplit'


def specs():
    result={}
    for scale in ['standard','robust','quantile']:
        for kind,ks in [('knn',[1,3,10]),('density_knn',[5,10]),('lof',[10,30]),('gmm',[3,10,20]),('mahalanobis',[10]),('ocsvm',[10])]:
            for k in ks:result[f'{kind}_{scale}_k{k}']={'kind':kind,'scale':scale,'k':k}
        for bandwidth in [.2,.5,1.]:
            result[f'kde_{scale}_b{bandwidth:g}']={'kind':'kde','scale':scale,'bandwidth':bandwidth}
    for bins in [10,20]:result[f'histogram_bins{bins}']={'kind':'histogram','bins':bins}
    result['empirical_tail_inductive']={'kind':'empirical_tail'}
    return result


def make_plan():
    x=read_train();splits={}
    for seed in [2026,2027,2028]:
        train,cal,dev=grouped_normal_split(x,seed)
        core=np.r_[train,cal]
        folds=grouped_folds(x,core,3,seed)
        assert not set(map(tuple,x[core]))&set(map(tuple,x[dev]))
        splits[str(seed)]={'core':core.tolist(),'development':dev.tolist(),'calibration_folds':[f.tolist() for f in folds]}
    value={'seeds':[2026,2027,2028],'k':3,'specs':specs(),'splits':splits,
           'fusion':{'knn_gmm_w025':.25,'knn_gmm_w050':.5,'knn_gmm_w075':.75},
           'primary_selector':'mean synthetic-family development balanced accuracy at alpha.05 over all three grouped splits',
           'secondary_selectors':['mean synthetic-family AUROC','minimum AUROC over all nine split-family combinations'],
           'tie_break':'mean AUROC then registered candidate order',
           'final_ensemble':'all 9 fitted fold scorers, mean continuous normalized score; min(1,2*mean(all 9 fold p values)); no best-seed selection',
           'fusion_normalizer':'fit each two-score asinh normalizer on reserved development NORMAL records only, independent from that fold calibration',
           'synthetic_policy':'original three families; generation seed=outer seed+70; no clinical test anomalies in development',
           'status':'exploratory follow-up after all original official outcomes observed',
           'coverage_conditions':'nominal normal-tail p decisions; grouped duplicates, cross-split selection and synthetic mismatch preclude unconditional calibration/performance claims',
           'code_hash':digest({p.name:p.read_text(encoding='utf-8') for p in [Path(__file__),BASE/'scripts'/'density_detectors.py',BASE/'scripts'/'detectors.py']})}
    value['plan_hash']=digest(value)
    return value


def summarize_scores(y,score,p,normal_n):
    family_n=(len(y)-normal_n)//3
    reports=[]
    for family in range(3):
        idx=np.r_[np.arange(normal_n),np.arange(normal_n+family*family_n,normal_n+(family+1)*family_n)]
        reports.append(metrics(y[idx],score[idx],p[idx]))
    return {'families':reports,'mean_auroc':float(np.mean([r['auroc'] for r in reports])),
            'worst_auroc':min(r['auroc'] for r in reports),'mean_balanced_accuracy':float(np.mean([r['balanced_accuracy'] for r in reports]))}


def fit(value):
    if (FOLDER/'freeze.json').exists():
        assert json.loads((FOLDER/'freeze.json').read_text())['plan_hash']==value['plan_hash'];return
    x=read_train();candidates=list(value['specs'])+list(value['fusion']);development={}
    for seed in value['seeds']:
        part=value['splits'][str(seed)];target=FOLDER/f'seed{seed}';target.mkdir(parents=True,exist_ok=True)
        completed=target/'development.json'
        if completed.exists():
            saved=json.loads(completed.read_text());assert saved['plan_hash']==value['plan_hash'];development[str(seed)]=saved['candidates'];continue
        core=np.array(part['core']);dev=np.array(part['development'])
        synth=synthetic_sets(x[core],x[dev],seed+70)
        validation=np.concatenate([x[dev]]+list(synth.values()))
        y=np.r_[np.zeros(len(dev),dtype=int),np.ones(len(validation)-len(dev),dtype=int)]
        records={name:[] for name in candidates};raw_dev={name:[] for name in candidates}
        for fold,indices in enumerate(part['calibration_folds']):
            cal=np.array(indices);train=core[~np.isin(core,cal)]
            assert not set(map(tuple,x[train]))&set(map(tuple,x[cal]))
            fold_models={};cal_scores={};val_scores={}
            for name,spec in value['specs'].items():
                cls=DensityDetector if spec['kind'] in ['kde','histogram','empirical_tail'] else VectorDetector
                model=cls(**spec,seed=seed+fold).fit(x[train])
                sc=model.score(x[cal]);sv=model.score(validation)
                fold_models[name]={'model':model,'calibrator':NormalCalibrator().fit(sc),'normalizer':ScoreNormalizer().fit(sc)}
                cal_scores[name]=sc;val_scores[name]=sv
            members=['knn_standard_k1','gmm_standard_k10']
            raw_c=np.stack([cal_scores[m] for m in members],axis=1)
            raw_v=np.stack([val_scores[m] for m in members],axis=1)
            norm=ScoreNormalizer().fit(raw_v[:len(dev)])
            for name,weight in value['fusion'].items():
                weights=np.array([weight,1-weight]);sc=norm.transform(raw_c)@weights;sv=norm.transform(raw_v)@weights
                fold_models[name]={'members':members,'feature_normalizer':norm,'weights':weights,
                                   'calibrator':NormalCalibrator().fit(sc),'normalizer':ScoreNormalizer().fit(sc)}
                val_scores[name]=sv
            for name,info in fold_models.items():
                records[name].append(info['calibrator'].p_values(val_scores[name]));raw_dev[name].append(info['normalizer'].transform(val_scores[name]))
            joblib.dump({'models':fold_models,'plan_hash':value['plan_hash']},target/f'fold{fold}.joblib',compress=3)
            print(json.dumps({'outer_seed':seed,'fold':fold,'fit':len(train),'calibration':len(cal),'candidate_count':len(candidates)}),flush=True)
        reports={}
        arrays={'y':y}
        for name in candidates:
            p=combine(np.stack(records[name]));s=np.mean(raw_dev[name],axis=0)
            reports[name]=summarize_scores(y,s,p,len(dev));arrays[name+'_score']=s;arrays[name+'_pvalue']=p
        np.savez_compressed(target/'development_predictions.npz',**arrays)
        save_json(completed,{'plan_hash':value['plan_hash'],'candidates':reports})
        development[str(seed)]=reports
    selection_rows=[]
    for name in candidates:
        reports=[development[str(seed)][name] for seed in value['seeds']]
        selection_rows.append({'name':name,'mean_balanced_accuracy':float(np.mean([r['mean_balanced_accuracy'] for r in reports])),
                               'mean_auroc':float(np.mean([r['mean_auroc'] for r in reports])),
                               'worst_auroc':min(r['worst_auroc'] for r in reports)})
    choices={key:max(selection_rows,key=lambda row:(row[key],row['mean_auroc']))['name'] for key in ['mean_balanced_accuracy','mean_auroc','worst_auroc']}
    frozen={'plan_hash':value['plan_hash'],'primary':choices['mean_balanced_accuracy'],'registered_selectors':choices,
            'development_rows':selection_rows,'test_used_for_selection':False}
    frozen['freeze_hash']=digest(frozen);save_json(FOLDER/'freeze.json',frozen)
    record_event('density_crossfit_selected',freeze_hash=frozen['freeze_hash'],choices=choices)
    print(json.dumps({'choices':choices,'candidate_count':len(candidates)}),flush=True)


def evaluate(value):
    frozen=json.loads((FOLDER/'freeze.json').read_text());assert frozen['plan_hash']==value['plan_hash']
    path=FOLDER/'holdout_results.json'
    if path.exists():assert json.loads(path.read_text())['freeze_hash']==frozen['freeze_hash'];return
    with zipfile.ZipFile(ROOT/'thyroid.zip') as archive:
        data=np.genfromtxt(io.BytesIO(archive.read('thyroid/test-set.csv')),delimiter=',',skip_header=1)
    x,y=data[:,:6],data[:,6].astype(int)
    train=read_train();train_rows=set(map(tuple,train));clean=np.array([tuple(row) not in train_rows for row in x])
    candidates=list(value['specs'])+list(value['fusion']);ss={n:[] for n in candidates};pp={n:[] for n in candidates}
    for seed in value['seeds']:
        for fold in range(3):
            bundle=joblib.load(FOLDER/f'seed{seed}'/f'fold{fold}.joblib');assert bundle['plan_hash']==value['plan_hash']
            raw={name:info['model'].score(x) for name,info in bundle['models'].items() if 'model' in info}
            for name,info in bundle['models'].items():
                if 'members' in info:
                    raw[name]=info['feature_normalizer'].transform(np.stack([raw[m] for m in info['members']],axis=1))@info['weights']
                ss[name].append(info['normalizer'].transform(raw[name]));pp[name].append(info['calibrator'].p_values(raw[name]))
    output={};arrays={'y':y,'without_train_overlap':clean}
    for name in candidates:
        s=np.mean(ss[name],axis=0);p=combine(np.stack(pp[name]))
        output[name]={'official':metrics(y,s,p),'without_train_overlap':metrics(y[clean],s[clean],p[clean])}
        arrays[name+'_score']=s;arrays[name+'_pvalue']=p
    np.savez_compressed(FOLDER/'holdout_predictions.npz',**arrays)
    report={'plan_hash':value['plan_hash'],'freeze_hash':frozen['freeze_hash'],'primary':frozen['primary'],
            'registered_selectors':frozen['registered_selectors'],'candidates':output,'test_based_selection':False,
            'follow_up':True,'fold_count':9,'train_overlap_test_rows':int((~clean).sum())}
    save_json(path,report)
    print(json.dumps({'primary':frozen['primary'],'selected_metrics':{key:output[name]['official'] for key,name in frozen['registered_selectors'].items()}}),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','fit','holdout'],default='prepare')
    args=parser.parse_args();value=make_plan();path=FOLDER/'plan.json'
    if path.exists():assert json.loads(path.read_text())['plan_hash']==value['plan_hash']
    else:save_json(path,value)
    if args.stage=='fit':fit(value)
    elif args.stage=='holdout':evaluate(value)
    else:print(json.dumps({'plan_hash':value['plan_hash'],'candidate_count':len(value['specs'])+len(value['fusion'])}),flush=True)


if __name__=='__main__':main()
