"""Normal-variation correction using only the same four retrieved reference images.

Each reference is scored against the other three. This supplies a global
reference-variation scale and per-reference-patch local radii. No query labels,
query-batch fitting, or additional normal image context is used.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from common import BASE,NormalCalibrator,digest,metrics,record_event,save_json
from patch_memory import PatchMemory,aggregate_patch_scores

ROOT=BASE/'results'/'four_reference_variation'
RECIPES=['wide_resnet50_2_224_d256','wide_resnet50_2_448_d256','dinov2_small_448_d384']
RULES=['raw','ratio_median','ratio_maximum','studentized','patch_local_ratio']


def relative_patch_score(query,bank,radii):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    reference=torch.as_tensor(bank,dtype=torch.float32,device=device)
    radius=torch.as_tensor(radii,dtype=torch.float32,device=device)
    radius=torch.clamp(radius,min=max(float(np.median(radii))*.1,1e-6))
    values=[]
    with torch.inference_mode():
        for offset in range(0,len(query),1024):
            q=torch.as_tensor(np.asarray(query[offset:offset+1024],dtype=np.float32),device=device)
            distance,nn=torch.cdist(q,reference).min(dim=1)
            values.append((distance/radius[nn]).cpu().numpy())
    return float(aggregate_patch_scores(np.concatenate(values)[None,:],.01)[0])


def plan():
    api=json.loads((BASE/'results'/'deepseek_flash_retrieved4_webp'/'frozen_plan.json').read_text())
    original=json.loads((BASE/'results'/'four_reference_local'/'plan.json').read_text())
    value={'api_plan_hash':api['plan_hash'],'raw_four_reference_plan_hash':original['plan_hash'],
           'recipes':RECIPES,'rules':RULES,'normal_reference_count':4,'top_fraction':.01,
           'global_reference_scale':'leave one reference image out against remaining three, aggregate top1% patch score; use median, max, or IQR floor .1*median',
           'local_patch_scale':'reference patch nearest distance to the other three reference images; candidate distance / radius of nearest reference patch, radius floor .1*median',
           'selection':'none: all 15 feature/rule combinations reported; no test winner selected',
           'status':'exploratory follow-up after raw same-four-reference outcomes observed',
           'code_hash':digest(Path(__file__).read_text(encoding='utf-8'))}
    value['plan_hash']=digest(value)
    return value,api


def score(value,api):
    stages={'development':api['image_development'],'calibration':api['image_calibration'],'holdout':api['official_image_test']}
    for recipe in RECIPES:
        folder=ROOT/recipe;folder.mkdir(parents=True,exist_ok=True)
        path=folder/'query_scores.json'
        saved=json.loads(path.read_text()) if path.exists() else {'plan_hash':value['plan_hash'],'scores':{}}
        assert saved['plan_hash']==value['plan_hash']
        raw=json.loads((BASE/'results'/'four_reference_local'/recipe/'query_scores.json').read_text())['scores']
        patches=np.load(BASE/'cache'/recipe/'patches.npy',mmap_mode='r')
        cached={}
        for stage,queries in stages.items():
            for index in queries:
                if str(index) in saved['scores']:continue
                references=tuple(sorted(api['image_reference_lists'][str(index)]))
                if references not in cached:
                    normal=[];all_radii=[]
                    for ref in references:
                        others=[i for i in references if i!=ref]
                        memory=PatchMemory();memory.bank=np.asarray(patches[others],dtype=np.float32).reshape(-1,patches.shape[-1])
                        radii=memory.patch_distances(np.asarray(patches[[ref]]))[0]
                        normal.append(float(aggregate_patch_scores(radii[None,:],.01)[0]));all_radii.append(radii)
                    cached[references]=(np.array(normal),np.concatenate(all_radii))
                normal,radii=cached[references]
                bank=np.asarray(patches[list(references)],dtype=np.float32).reshape(-1,patches.shape[-1])
                s=raw[str(index)];median=float(np.median(normal));iqr=float(np.quantile(normal,.75)-np.quantile(normal,.25))
                saved['scores'][str(index)]={'raw':s,'ratio_median':s/max(median,1e-6),
                    'ratio_maximum':s/max(float(normal.max()),1e-6),
                    'studentized':(s-median)/max(iqr,.1*median,1e-6),
                    'patch_local_ratio':relative_patch_score(patches[index],bank,radii),
                    'reference_loo_scores':normal.tolist(),'references_sorted':list(references)}
            save_json(path,saved)
            print(json.dumps({'recipe':recipe,'stage':stage,'completed':len(saved['scores'])}),flush=True)


def summarize(value,api):
    manifest=json.loads((BASE/'results'/'image_manifest.json').read_text())
    result={}
    for recipe in RECIPES:
        folder=ROOT/recipe;saved=json.loads((folder/'query_scores.json').read_text());assert saved['plan_hash']==value['plan_hash']
        result[recipe]={}
        for rule in RULES:
            domains={}
            for domain in ['hazelnut','zipper']:
                cal=[saved['scores'][str(i)][rule] for i in api['image_calibration'] if manifest[i]['domain']==domain]
                ii=np.array([i for i in api['official_image_test'] if manifest[i]['domain']==domain])
                s=np.array([saved['scores'][str(i)][rule] for i in ii]);p=NormalCalibrator().fit(cal).p_values(s)
                y=np.array([manifest[i]['label'] for i in ii])
                domains[domain]=metrics(y,s,p)
                np.savez_compressed(folder/f'{rule}_{domain}_predictions.npz',indices=ii,y=y,score=s,pvalue=p)
            domains['image_macro']={key:float(np.mean([domains[d][key] for d in ['hazelnut','zipper']])) for key in ['auroc','average_precision','f1','balanced_accuracy']}
            result[recipe][rule]=domains
        print(recipe,json.dumps({rule:r['image_macro'] for rule,r in result[recipe].items()}),flush=True)
    save_json(ROOT/'holdout_results.json',{'plan_hash':value['plan_hash'],'recipes':result,'selection':'none; all results descriptive exploratory ablations','new_api_calls':0})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','score','summarize'],default='prepare')
    args=parser.parse_args();value,api=plan();path=ROOT/'plan.json'
    if path.exists():assert json.loads(path.read_text())['plan_hash']==value['plan_hash']
    else:save_json(path,value);record_event('reference_variation_registered',plan_hash=value['plan_hash'])
    if args.stage=='score':score(value,api)
    elif args.stage=='summarize':summarize(value,api)
    else:print(json.dumps({'plan_hash':value['plan_hash'],'recipes':len(RECIPES),'rules':RULES}),flush=True)


if __name__=='__main__':main()
