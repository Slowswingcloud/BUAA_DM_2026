"""Vary cross-fit partitions, keeping the original core/dev data and model seeds.

This measures partition sensitivity, not all sources of training uncertainty.
The original K3 protocol and artifacts remain unchanged.
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from common import BASE,digest,record_event,save_json
from run_crossfit import fit,evaluate,grouped_folds
from run_tabular import read_train


def make_plan(seed):
    source=json.loads((BASE/'results'/'crossfit_wrn448_k3_seed2026'/'plan.json').read_text())
    value=copy.deepcopy(source)
    value.pop('plan_hash')
    table=read_train()
    for domain,part in value['domains'].items():
        core=np.array(part['core'],dtype=int)
        if domain in ['hazelnut','zipper']:
            folds=np.array_split(np.random.default_rng(seed).permutation(core),3)
        else:
            folds=grouped_folds(table,core,3,seed=seed)
        part['calibration_folds']=[f.tolist() for f in folds]
    value.update({'primary':False,'source_plan_hash':source['plan_hash'],'fold_shuffle_seed':seed,
                  'model_random_seeds':'unchanged: 2026+fold; isolate partition sensitivity',
                  'selection':'none; all 2026/2027/2028 partition outcomes reported, no seed winner selected',
                  'status':'exploratory robustness follow-up after original K3 outcomes observed',
                  'robustness_code_hash':digest(Path(__file__).read_text(encoding='utf-8'))})
    value['plan_hash']=digest(value)
    return value


def summarize():
    root=BASE/'results'
    folders=[root/'crossfit_wrn448_k3_seed2026']+[root/f'crossfit_wrn448_k3_foldseed{s}' for s in [2027,2028]]
    reports=[json.loads((p/'holdout_summary.json').read_text()) for p in folders]
    output={'scope':'partition sensitivity only; core/development data and per-fold detector seeds held fixed',
            'seeds':[2026,2027,2028],'test_based_selection':False,'domains':{},'macro':{}}
    for domain in ['hazelnut','zipper','thyroid_knn']:
        output['domains'][domain]={}
        for metric in ['auroc','average_precision','f1','balanced_accuracy']:
            vals=[r[domain]['safe_2mean_alpha005'][metric] for r in reports]
            output['domains'][domain][metric]={'values':vals,'mean':float(np.mean(vals)),'sample_std':float(np.std(vals,ddof=1))}
    for metric in ['auroc','average_precision','f1','balanced_accuracy']:
        vals=[r['shared_nearest_neighbor']['macro_'+metric] for r in reports]
        output['macro'][metric]={'values':vals,'mean':float(np.mean(vals)),'sample_std':float(np.std(vals,ddof=1))}
    save_json(root/'crossfit_partition_robustness.json',output)
    print(json.dumps(output['macro']),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,choices=[2027,2028],default=2027)
    parser.add_argument('--stage',choices=['prepare','fit','holdout','summarize'],default='prepare')
    args=parser.parse_args()
    if args.stage=='summarize':
        summarize();return
    folder=BASE/'results'/f'crossfit_wrn448_k3_foldseed{args.seed}'
    value=make_plan(args.seed)
    path=folder/'plan.json'
    if path.exists():
        assert json.loads(path.read_text())['plan_hash']==value['plan_hash']
    else:
        save_json(path,value)
        record_event('crossfit_robustness_frozen',plan_hash=value['plan_hash'],fold_seed=args.seed)
    if args.stage=='fit':fit(folder,value)
    elif args.stage=='holdout':evaluate(folder,value)
    else: print(json.dumps({'fold_seed':args.seed,'plan_hash':value['plan_hash']}),flush=True)


if __name__=='__main__':
    main()
