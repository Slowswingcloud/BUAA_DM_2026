"""Train-selected common evidence weight across images and numeric records.

Reuses existing paid answers. Fits each local normality model on its original
fit split, disjoint from shared API calibration; never calibrates the170-image
default cross-fit model on records already in that model's fitting core.
"""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from common import BASE,digest,save_json,record_event,NormalCalibrator,metrics
from run_tabular import read_train
from shared_reference_numeric import SharedReferenceNumeric
from batched_numeric_protocol import NumericBuilder,unique_stage_scores
from patch_memory import aggregate_patch_scores
from evidence_fusion import select_weight,blend
from cache_provenance import recipe_identity

FOLDER=BASE/'results/api_local_evidence_fusion'
DOMAINS=['hazelnut','zipper','thyroid']


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def make_plan():
    images=BASE/'results/deepseek_flash_retrieved4_webp';table=BASE/'results/deepseek_flash_batch20_complete'
    assert read(images/'comparison_results.json')['full_coverage'] and read(table/'comparison_results.json')['full_coverage']
    value={'api_image_plan_hash':read(images/'frozen_plan.json')['plan_hash'],'api_numeric_plan_hash':read(table/'frozen_plan.json')['plan_hash'],
        'api_weights':[0.,.25,.5,.75,1.],'selection':'shared weight by equal-domain development AUROC, AP tie-break, then lower API weight; calibration and official outcomes excluded',
        'normalizer':'asinh with median/IQR of10 normal development scores per expert/domain; empirical tail calibration after weight freeze',
        'image_local':'existing WRN448 normal-only kcenter2048,top1%; original140 fit normals,30 shared calibration,API20 train development per class',
        'table_local':'1NN on1280 normal source-fit rows, same frozen standardization and3-decimal precision asAPI;282 shared calibration;API20 normal/synthetic development',
        'calibration_policy':'same actual normal record IDs for both experts; excluded from local fitting. Current170-image K3 default is not reused as an expert because its fit core contains API calibration rows.',
        'api_calls':0,'status':'exploratory after previous official outcomes observed; no independent-confirmatory claim',
        'code_hash':digest({p.name:p.read_text(encoding='utf-8') for p in [Path(__file__),BASE/'scripts/evidence_fusion.py',BASE/'scripts/shared_reference_numeric.py']}),
        'source_freezes':{d:read(BASE/f'results/images_wide_resnet50_2_448_seed2026/{d}/freeze.json')['freeze_hash'] for d in DOMAINS[:2]}}
    value['plan_hash']=digest(value);return value


def api_rows():
    rows=[json.loads(s) for s in (BASE/'results/deepseek_flash_retrieved4_webp/responses.jsonl').read_text(encoding='utf-8').splitlines()]
    result={}
    for row in rows:
        if row['status']=='ok' and row['modality']=='image':result.setdefault(row['id'],row)
    return result


def image_evidence(domain,role):
    folder=BASE/f'results/images_wide_resnet50_2_448_seed2026/{domain}'
    bundle=joblib.load(folder/'frozen_models.joblib');name=bundle['normal_only'];model=bundle['models'][name]
    assert name=='patch_kcenter_top0.01' and model['type']=='patch'
    cache=BASE/'cache/wide_resnet50_2_448_d256'
    assert recipe_identity(read(cache/'metadata.json'))==recipe_identity(bundle['cache_metadata'])
    manifest=read(BASE/'results/image_manifest.json');plan=read(BASE/'results/deepseek_flash_retrieved4_webp/frozen_plan.json')
    key={'development':'image_development','calibration':'image_calibration','holdout':'official_image_test'}[role]
    ids=[i for i in plan[key] if manifest[i]['domain']==domain]
    if role=='calibration':assert set(ids)==set(bundle['split']['calibration']) and not set(ids)&set(bundle['split']['fit'])
    if role=='development':assert not set(ids)&set(bundle['split']['fit']) and not set(ids)&set(bundle['split']['calibration'])
    patches=np.load(cache/'patches.npy',mmap_mode='r')
    local=aggregate_patch_scores(model['memory'].patch_distances(np.asarray(patches[ids])),model['top_fraction'])
    rows=api_rows();api=np.array([rows[f'image:{i}']['anomaly_score'] for i in ids])
    return {'ids':np.array([f'image:{i}' for i in ids]),'score':np.column_stack([local,api]),
            'y':np.array([manifest[i]['label'] for i in ids],dtype=int)}


def table_evidence(role):
    plan=read(BASE/'results/deepseek_flash_batch20_complete/frozen_plan.json');builder=NumericBuilder(plan)
    rows=[json.loads(s) for s in (BASE/'results/deepseek_flash_batch20_complete/responses.jsonl').read_text(encoding='utf-8').splitlines()]
    api=unique_stage_scores(rows,role);ids=sorted(api)
    split=read(BASE/'results/tabular_round2_seed2026/split.json');train=read_train()
    fit=np.array(builder.standardize(train[split['fit']]))
    model=SharedReferenceNumeric('knn1').fit(fit);local=model.score(np.array(builder.rows(ids)))
    if role=='development':y=np.array([int(i.startswith('synthetic:')) for i in ids])
    elif role=='calibration':
        assert len(ids)==282 and not {int(i.split(':')[1]) for i in ids}&set(split['fit'])
        y=np.zeros(len(ids),dtype=int)
    else:
        data=np.load(BASE/'results/deepseek_flash_batch20_complete/holdout_predictions.npz');pos={int(v):j for j,v in enumerate(data['indices'])}
        y=np.array([data['y'][pos[int(i.split(':')[1])]] for i in ids])
    return {'ids':np.array(ids),'score':np.column_stack([local,[api[i] for i in ids]]),'y':y}


def evidence(domain,role):
    path=FOLDER/f'{domain}_{role}_evidence.npz'
    if path.exists():
        data=np.load(path);return {name:data[name] for name in data.files}
    data=table_evidence(role) if domain=='thyroid' else image_evidence(domain,role)
    np.savez_compressed(path,**data)
    print(json.dumps({'evidence_saved':domain,'role':role,'n':len(data['ids'])}),flush=True)
    return data


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','development','holdout'],default='prepare');args=parser.parse_args()
    FOLDER.mkdir(parents=True,exist_ok=True);candidate=make_plan();path=FOLDER/'frozen_plan.json'
    if path.exists():plan=read(path);assert plan['plan_hash']==candidate['plan_hash']
    else:plan=candidate;save_json(path,plan);record_event('api_local_fusion_plan_frozen',plan_hash=plan['plan_hash'])
    if args.stage=='prepare':print(json.dumps(plan),flush=True);return
    selection_path=FOLDER/'development_selection.json'
    if args.stage=='development':
        if selection_path.exists():raise RuntimeError('Development choice already frozen')
        development={domain:evidence(domain,'development') for domain in DOMAINS}
        choice=select_weight(development,plan['api_weights']);choice['plan_hash']=plan['plan_hash']
        save_json(selection_path,choice)
        # These records are collected after selection; never passed to selector.
        for domain in DOMAINS:evidence(domain,'calibration')
        print(json.dumps(choice),flush=True);return
    choice=read(selection_path);assert choice['plan_hash']==plan['plan_hash']
    if (FOLDER/'holdout_results.json').exists():raise RuntimeError('Completed fusion study already frozen')
    predictions={domain:evidence(domain,'holdout') for domain in DOMAINS};results={}
    for weight in plan['api_weights']:
        domains={}
        for domain in DOMAINS:
            d=predictions[domain];cal=evidence(domain,'calibration');norm=choice['normalizers'][domain]
            score=blend(d['score'],norm,weight);p=NormalCalibrator().fit(blend(cal['score'],norm,weight)).p_values(score)
            domains[domain]=metrics(d['y'],score,p)
            np.savez_compressed(FOLDER/f'{domain}_weight{weight:g}_predictions.npz',ids=d['ids'],y=d['y'],score=score,pvalue=p)
        results[str(weight)]={'domains':domains,'macro':{name:float(np.mean([m[name] for m in domains.values()])) for name in ['auroc','average_precision','f1','balanced_accuracy']}}
    output={'plan_hash':plan['plan_hash'],'selected_api_weight':choice['selected_api_weight'],'results':results,'coverage':sum(len(d['ids']) for d in predictions.values()),
            'api_calls':0,'interpretation':'This local140/1280 normal-fit fusion is distinct from current170/1562 K3 default. Shared normal calibration is disjoint from fitting; score normalization and shared weight use training development only. Historical exploration still limits confirmatory claims.'}
    assert output['coverage']==2035
    save_json(FOLDER/'holdout_results.json',output);record_event('api_local_fusion_complete',selected_weight=choice['selected_api_weight'],macro=results[str(choice['selected_api_weight'])]['macro'])
    print(json.dumps(output),flush=True)


if __name__=='__main__':main()
