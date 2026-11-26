"""Choose a shared fold-p merger using reserved TRAIN development data only.

Candidate mergers are dependency-robust if each component p is valid. Choosing
among them using dependent development results adds selection uncertainty;
this experiment makes no unconditional conformal-coverage claim.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from common import BASE,digest,metrics,record_event,save_json

RULES=['mean2','order2','maximum','bonferroni']
SOURCE=BASE/'results'/'crossfit_wrn448_k3_seed2026'
FOLDER=BASE/'results'/'crossfit_pmerge_development_selected'


def merge(p,rule):
    p=np.asarray(p,dtype=float)
    if p.shape[0]!=3 or p.ndim!=2:
        raise ValueError('This registered study requires exactly three folds')
    if rule=='mean2':value=2*p.mean(axis=0)
    elif rule=='order2':value=1.5*np.sort(p,axis=0)[1]
    elif rule=='maximum':value=p.max(axis=0)
    elif rule=='bonferroni':value=3*p.min(axis=0)
    else:raise ValueError(rule)
    return np.minimum(1.,value)


def plan():
    source=json.loads((SOURCE/'plan.json').read_text())
    value={'rules':RULES,'alpha':.05,'source_plan_hash':source['plan_hash'],
           'domains':['hazelnut','zipper','thyroid_knn'],
           'primary_choice':'one shared merger, highest equal-domain development balanced accuracy; thyroid averages three synthetic families; ties retain registered rule order',
           'selection_uses':'reserved train normals, labelled TRAIN image anomalies, TRAIN-derived synthetic table anomalies',
           'holdout_used_for_rule_selection':False,'status':'exploratory after original K3 holdout observed; no independent-validation or unconditional-coverage claim',
           'source':'Vovk & Wang 2019 manuscript introduction, Ruger fixed-order K/r*p_(r), Bonferroni and 2mean',
           'code_hash':digest(Path(__file__).read_text(encoding='utf-8'))}
    value['plan_hash']=digest(value)
    return value,source


def develop(value,source):
    target=FOLDER/'freeze.json'
    if target.exists():
        saved=json.loads(target.read_text());assert saved['plan_hash']==value['plan_hash'];return
    reports=[]
    for rule in RULES:
        result={};objectives=[]
        for domain in value['domains']:
            saved=np.load(SOURCE/domain/'development_predictions.npz')
            p=merge(saved['fold_pvalues'],rule)
            y=saved['y'];score=saved['score']
            if domain=='thyroid_knn':
                normal_n=len(source['domains'][domain]['development_normal'])
                anomaly_n=(len(y)-normal_n)//3
                family=[]
                for j in range(3):
                    ii=np.r_[np.arange(normal_n),np.arange(normal_n+j*anomaly_n,normal_n+(j+1)*anomaly_n)]
                    family.append(metrics(y[ii],score[ii],p[ii]))
                result[domain]={'synthetic_families':family,'mean_balanced_accuracy':float(np.mean([r['balanced_accuracy'] for r in family]))}
                objectives.append(result[domain]['mean_balanced_accuracy'])
            else:
                result[domain]=metrics(y,score,p);objectives.append(result[domain]['balanced_accuracy'])
        reports.append({'rule':rule,'development_macro_balanced_accuracy':float(np.mean(objectives)),'domains':result})
    selected=max(reports,key=lambda r:r['development_macro_balanced_accuracy'])['rule']
    freeze={'plan_hash':value['plan_hash'],'selected_rule':selected,'development_results':reports,'test_used_for_selection':False}
    freeze['freeze_hash']=digest(freeze)
    save_json(target,freeze)
    record_event('pmerge_rule_development_frozen',selected=selected,freeze_hash=freeze['freeze_hash'])
    print(json.dumps({'selected_rule':selected,'development_objectives':{r['rule']:r['development_macro_balanced_accuracy'] for r in reports}}),flush=True)


def evaluate(value):
    frozen=json.loads((FOLDER/'freeze.json').read_text());assert frozen['plan_hash']==value['plan_hash']
    all_results={}
    for rule in RULES:
        domains={}
        for domain in value['domains']:
            saved=np.load(SOURCE/domain/'holdout_predictions.npz')
            p=merge(saved['fold_pvalues'],rule)
            domains[domain]=metrics(saved['y'],saved['score'],p)
            target=FOLDER/rule
            target.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(target/f'{domain}_predictions.npz',indices=saved['indices'],y=saved['y'],score=saved['score'],pvalue=p)
        macro={key:float(np.mean([r[key] for r in domains.values()])) for key in ['auroc','average_precision','f1','balanced_accuracy']}
        all_results[rule]={'domains':domains,'macro':macro,'chosen_using_development':rule==frozen['selected_rule']}
    output={'plan_hash':value['plan_hash'],'freeze_hash':frozen['freeze_hash'],'selected_rule':frozen['selected_rule'],
            'results':all_results,'continuous_ranking':'unchanged fixed fold-normalized score; mergers change p decisions, not this score AUROC/AP',
            'follow_up':True,'test_based_selection':False}
    save_json(FOLDER/'holdout_results.json',output)
    print(json.dumps({'selected':frozen['selected_rule'],'macro':{k:r['macro'] for k,r in all_results.items()}}),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','development','holdout'],default='prepare')
    args=parser.parse_args();value,source=plan()
    path=FOLDER/'plan.json'
    if path.exists():assert json.loads(path.read_text())['plan_hash']==value['plan_hash']
    else:save_json(path,value)
    if args.stage=='development':develop(value,source)
    elif args.stage=='holdout':evaluate(value)
    else:print(json.dumps({'plan_hash':value['plan_hash']}),flush=True)


if __name__=='__main__':
    main()
