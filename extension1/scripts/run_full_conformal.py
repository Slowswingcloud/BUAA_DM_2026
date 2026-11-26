"""Fixed full-conformal follow-up, with no fold or threshold selection on test."""
import argparse
import io
import json
import zipfile
from pathlib import Path
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from common import BASE,ROOT,digest,metrics,record_event,save_json
from full_conformal import FullConformalNN,FullConformalRetrieval
from patch_memory import PatchMemory,aggregate_patch_scores
from run_tabular import read_train

FOLDER=BASE/'results'/'full_conformal_normality'
RECIPES=['wide_resnet50_2_448_d256','dinov2_small_448_d384']


class CachedPatchScorer:
    def __init__(self,recipe):
        self.patches=np.load(BASE/'cache'/recipe/'patches.npy',mmap_mode='r');self.cache={}

    def __call__(self,index,references):
        references=tuple(sorted(map(int,references)));key=(int(index),references)
        if key not in self.cache:
            memory=PatchMemory();memory.bank=np.asarray(self.patches[list(references)],dtype=np.float32).reshape(-1,self.patches.shape[-1])
            self.cache[key]=float(aggregate_patch_scores(memory.patch_distances(np.asarray(self.patches[[index]])),.01)[0])
        return self.cache[key]


def plan():
    api=json.loads((BASE/'results'/'deepseek_flash_retrieved4_webp'/'frozen_plan.json').read_text())
    table=json.loads((BASE/'results'/'tabular_round2_seed2026'/'split.json').read_text())
    manifest=json.loads((BASE/'results'/'image_manifest.json').read_text())
    value={'recipes':RECIPES,'primary_recipe':RECIPES[0],'image_pool':api['image_gallery'],
           'image_retrieval':'four cosine neighbours from fixed WRN224 global features; tie-break by image pixel-file SHA256; exclude target itself',
           'nonconformity':'image: mean top1% patch nearest distances to retrieved four images; table: nearest reference vector distance',
           'full_conformal':'augment reference pool with each query individually; recompute normal scores affected by query; p=(1+number(updated normal score >= query score))/(pool_size+1)',
           'table_reference':table['fit']+table['calibration'],'table_scaler_fit':table['development'],
           'table_scaler':'StandardScaler learned from separate reserved normal development rows, not conformal reference pool or query',
           'alpha_primary':.05,'alpha_sensitivity':[.01,.025,.10],'tuning':'none; WRN primary, DINO predeclared ablation; no best recipe or alpha selected from test',
           'status':'exploratory after original official scores observed; exchangeability not established by this benchmark',
           'reference_budget':'gallery140 image normals; full-conformal inference also updates all140 normal reference scores, unlike API four-image context. Not a claim of equal computation/information processing.',
           'manifest_digest':digest(manifest),'code_hash':digest({p.name:p.read_text(encoding='utf-8') for p in [Path(__file__),BASE/'scripts'/'full_conformal.py']})}
    value['plan_hash']=digest(value)
    return value,api,manifest


def run(value,api,manifest):
    features=np.load(BASE/'cache'/'wide_resnet50_2_224_d256'/'global.npy')
    keys=np.array([r['sha256'] for r in manifest])
    for recipe in RECIPES:
        folder=FOLDER/recipe;folder.mkdir(parents=True,exist_ok=True)
        for domain,pool in value['image_pool'].items():
            path=folder/f'{domain}_query_scores.json'
            saved=json.loads(path.read_text()) if path.exists() else {'plan_hash':value['plan_hash'],'queries':{}}
            assert saved['plan_hash']==value['plan_hash']
            base_path=folder/f'{domain}_base_scores.json'
            base=json.loads(base_path.read_text())['scores'] if base_path.exists() else None
            engine=FullConformalRetrieval(pool,features,keys,CachedPatchScorer(recipe),base_scores=base)
            if base is None:save_json(base_path,{'plan_hash':value['plan_hash'],'scores':engine.base_scores.tolist(),'refs':[r.tolist() for r in engine.base_refs]})
            for stage,queries in [('development',api['image_development']),('calibration_diagnostic',api['image_calibration']),('holdout',api['official_image_test'])]:
                queries=[i for i in queries if manifest[i]['domain']==domain]
                for index in queries:
                    if str(index) not in saved['queries']:saved['queries'][str(index)]={**engine.predict_one(index),'role':stage}
                save_json(path,saved)
                print(json.dumps({'recipe':recipe,'domain':domain,'stage':stage,'completed':len(saved['queries'])}),flush=True)
    x=read_train();reference=np.array(value['table_reference']);scale_fit=np.array(value['table_scaler_fit'])
    assert not set(map(tuple,x[reference]))&set(map(tuple,x[scale_fit]))
    scaler=StandardScaler().fit(x[scale_fit]);model=FullConformalNN().fit(scaler.transform(x[reference]))
    with zipfile.ZipFile(ROOT/'thyroid.zip') as archive:
        data=np.genfromtxt(io.BytesIO(archive.read('thyroid/test-set.csv')),delimiter=',',skip_header=1)
    s,p=model.predict(scaler.transform(data[:,:6]));y=data[:,6].astype(int)
    np.savez_compressed(FOLDER/'thyroid_predictions.npz',indices=np.arange(len(y)),y=y,score=s,pvalue=p)
    joblib.dump({'model':model,'scaler':scaler,'plan_hash':value['plan_hash']},FOLDER/'thyroid_model.joblib',compress=3)
    summarize(value,api,manifest)


def summarize(value,api,manifest):
    table=np.load(FOLDER/'thyroid_predictions.npz');results={}
    for recipe in RECIPES:
        domains={}
        for domain in ['hazelnut','zipper']:
            saved=json.loads((FOLDER/recipe/f'{domain}_query_scores.json').read_text());assert saved['plan_hash']==value['plan_hash']
            indices=np.array([i for i in api['official_image_test'] if manifest[i]['domain']==domain])
            rows=[saved['queries'][str(i)] for i in indices]
            y=np.array([manifest[i]['label'] for i in indices]);s=np.array([r['score'] for r in rows]);p=np.array([r['pvalue'] for r in rows])
            domains[domain]={'official':metrics(y,s,p),'p_ranking_auroc':metrics(y,-p)['auroc'],
                              'sensitivity':{str(a):metrics(y,s,p,alpha=a) for a in value['alpha_sensitivity']},
                              'mean_updated_normal_rows_per_query':float(np.mean([len(r['affected_reference_rows']) for r in rows]))}
            np.savez_compressed(FOLDER/recipe/f'{domain}_predictions.npz',indices=indices,y=y,score=s,pvalue=p)
        domains['thyroid']={'official':metrics(table['y'],table['score'],table['pvalue']),
                            'sensitivity':{str(a):metrics(table['y'],table['score'],table['pvalue'],alpha=a) for a in value['alpha_sensitivity']}}
        macro={key:float(np.mean([r['official'][key] for r in domains.values()])) for key in ['auroc','average_precision','f1','balanced_accuracy']}
        results[recipe]={'domains':domains,'macro':macro}
        print(recipe,json.dumps({'macro':macro,'domains':{d:r['official'] for d,r in domains.items()}}),flush=True)
    save_json(FOLDER/'holdout_results.json',{'plan_hash':value['plan_hash'],'primary_recipe':value['primary_recipe'],'recipes':results,'test_used_for_selection':False,'new_api_calls':0,'follow_up':True})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','run'],default='prepare')
    args=parser.parse_args();value,api,manifest=plan();path=FOLDER/'plan.json'
    if path.exists():assert json.loads(path.read_text())['plan_hash']==value['plan_hash']
    else:save_json(path,value);record_event('full_conformal_registered',plan_hash=value['plan_hash'])
    if args.stage=='run':run(value,api,manifest)
    else:print(json.dumps({'plan_hash':value['plan_hash'],'primary':value['primary_recipe']}),flush=True)


if __name__=='__main__':main()
