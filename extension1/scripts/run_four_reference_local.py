"""Exactly the same four normal images as the retrieved DeepSeek comparator.

Fixed feature recipes, all reference patches, no fitting on other gallery images.
The retrieval gallery and selected reference IDs are shared with the API.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from common import BASE,NormalCalibrator,digest,metrics,record_event,save_json
from patch_memory import PatchMemory,aggregate_patch_scores
from compare_frontier import paired

RECIPES=['wide_resnet50_2_224_d256','wide_resnet50_2_448_d256','dinov2_small_448_d384']
FOLDER=BASE/'results'/'four_reference_local'


def plan():
    source=json.loads((BASE/'results'/'deepseek_flash_retrieved4_webp'/'frozen_plan.json').read_text(encoding='utf-8'))
    manifest=json.loads((BASE/'results'/'image_manifest.json').read_text(encoding='utf-8'))
    value={'api_plan_hash':source['plan_hash'],'recipes':RECIPES,'top_fraction':.01,
           'memory':'all patches of exactly the four API reference images for each query; no other reference vectors',
           'retrieval':'use frozen API query-to-reference list, without re-ranking or labels',
           'hyperparameter_selection':'none; report every predeclared feature recipe; no test winner selected',
           'status':'follow-up after original API and crossfit outcomes observed',
           'manifest_digest':digest(manifest),'cache_metadata_digests':{name:digest(json.loads((BASE/'cache'/name/'metadata.json').read_text(encoding='utf-8'))) for name in RECIPES},
           'code_hash':digest(Path(__file__).read_text(encoding='utf-8'))}
    for query,refs in source['image_reference_lists'].items():
        q=int(query)
        assert len(refs)==4 and len(set(refs))==4 and q not in refs
        assert all(manifest[i]['domain']==manifest[q]['domain'] and manifest[i]['split']=='train' and manifest[i]['label']==0 for i in refs)
    value['plan_hash']=digest(value)
    return value,source,manifest


def score(value,source,manifest):
    stages={'development':source['image_development'],'calibration':source['image_calibration'],'holdout':source['official_image_test']}
    for recipe in RECIPES:
        target=FOLDER/recipe;target.mkdir(parents=True,exist_ok=True)
        checkpoint=target/'query_scores.json'
        saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else {'plan_hash':value['plan_hash'],'scores':{}}
        assert saved['plan_hash']==value['plan_hash']
        cache=np.load(BASE/'cache'/recipe/'patches.npy',mmap_mode='r')
        for role,indices in stages.items():
            for index in indices:
                if str(index) in saved['scores']:continue
                refs=source['image_reference_lists'][str(index)]
                memory=PatchMemory()
                # No coreset removes information from the four shared reference images.
                memory.bank=np.asarray(cache[refs],dtype=np.float32).reshape(-1,cache.shape[-1])
                raw=aggregate_patch_scores(memory.patch_distances(np.asarray(cache[[index]])),.01)[0]
                saved['scores'][str(index)]=float(raw)
            save_json(checkpoint,saved)
            print(json.dumps({'recipe':recipe,'stage':role,'scored_queries':len(saved['scores'])}),flush=True)


def summarize(value,source,manifest):
    api_folder=BASE/'results'/'deepseek_flash_retrieved4_webp'
    api_report=json.loads((api_folder/'comparison_results.json').read_text());assert api_report['full_coverage']
    api=np.load(api_folder/'holdout_predictions.npz')
    all_results={}
    for recipe in RECIPES:
        target=FOLDER/recipe
        saved=json.loads((target/'query_scores.json').read_text());assert saved['plan_hash']==value['plan_hash']
        report={};bootstraps=[]
        for j,domain in enumerate(['hazelnut','zipper']):
            cal=np.array([saved['scores'][str(i)] for i in source['image_calibration'] if manifest[i]['domain']==domain])
            ids=api[domain+'_ids'];indices=np.array([int(v.split(':')[1]) for v in ids])
            s=np.array([saved['scores'][str(i)] for i in indices]);p=NormalCalibrator().fit(cal).p_values(s)
            y=np.array([manifest[i]['label'] for i in indices]);assert np.array_equal(y,api[domain+'_y'])
            am=metrics(y,api[domain+'_score'],api[domain+'_pvalue']);lm=metrics(y,s,p)
            samples=paired(y,s,api[domain+'_score'],p<=.05,api[domain+'_pvalue']<=.05,2026+j)
            bootstraps.append(samples)
            report[domain]={'local':lm,'api':am,'matched_test_n':len(y)}
            np.savez_compressed(target/f'{domain}_predictions.npz',indices=indices,y=y,score=s,pvalue=p)
        keys=['auroc','average_precision','f1','balanced_accuracy']
        macro={who:{key:float(np.mean([report[d][who][key] for d in ['hazelnut','zipper']])) for key in keys} for who in ['local','api']}
        bs=np.mean(bootstraps,axis=0)
        report['image_equal_domain_macro']=macro
        report['image_macro_difference']={key:{'point':macro['local'][key]-macro['api'][key],'ci95':np.quantile(bs[:,j],[.025,.975]).tolist()} for j,key in enumerate(keys)}
        all_results[recipe]=report
        print(recipe,json.dumps(macro),flush=True)
    save_json(FOLDER/'comparison_results.json',{'plan_hash':value['plan_hash'],'recipes':all_results,
              'scope':'image-only: same four actual normal reference image IDs and same retrieval gallery; image resolution/encoder and spatial context processing differ. Table not added to this controlled comparison.',
              'selection':'none; all three feature recipes retained; no reference-budget superiority claim from unequal-budget primary',
              'new_api_calls':0,'bootstrap':'1000 paired stratified conditional resamples; descriptive, exploration not corrected'})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','score','summarize'],default='prepare')
    args=parser.parse_args();value,source,manifest=plan();path=FOLDER/'plan.json'
    if path.exists():assert json.loads(path.read_text())['plan_hash']==value['plan_hash']
    else:save_json(path,value);record_event('four_reference_local_registered',plan_hash=value['plan_hash'])
    if args.stage=='score':score(value,source,manifest)
    elif args.stage=='summarize':summarize(value,source,manifest)
    else:print(json.dumps({'plan_hash':value['plan_hash'],'recipes':RECIPES}),flush=True)


if __name__=='__main__':main()
