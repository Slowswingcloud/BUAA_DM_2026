"""Paired numeric-only follow-up; reject partial API experiments."""
import json
import numpy as np
from common import BASE,metrics,save_json
from api_budget import total_spend
from compare_frontier import paired


def main():
    root=BASE/'results';models={};plans={}
    local=np.load(root/'crossfit_wrn448_k3_seed2026'/'thyroid_knn'/'holdout_predictions.npz')
    indices=local['indices'];y=local['y']
    models['local_k3']=(local['score'],local['pvalue'])
    for model in ['pro','flash']:
        folder=root/f'deepseek_{model}_batch20_complete'
        if not (folder/'comparison_results.json').exists():continue
        report=json.loads((folder/'comparison_results.json').read_text())
        if not report['full_coverage']:continue
        data=np.load(folder/'holdout_predictions.npz');pos={int(i):j for j,i in enumerate(data['indices'])}
        ii=np.array([pos[int(i)] for i in indices]);assert np.array_equal(y,data['y'][ii])
        models[f'{model}_batch20']=(data['score'][ii],data['pvalue'][ii])
        plans[model]=report['plan_hash']
    if 'pro_batch20' not in models:raise RuntimeError('Complete Pro coverage required')
    original=np.load(root/'deepseek_flash'/'holdout_predictions.npz')
    pos={int(v.split(':')[1]):j for j,v in enumerate(original['thyroid_ids'])}
    ii=np.array([pos[int(i)] for i in indices]);assert np.array_equal(y,original['thyroid_y'][ii])
    models['flash_original_single']=(original['thyroid_score'][ii],original['thyroid_pvalue'][ii])
    results={name:metrics(y,s,p) for name,(s,p) in models.items()};comparisons={};stored_boot={}
    names=['auroc','average_precision','f1','balanced_accuracy']
    pairs=[('local_k3','pro_batch20'),('local_k3','flash_original_single')]
    if 'flash_batch20' in models:pairs += [('pro_batch20','flash_batch20'),('local_k3','flash_batch20'),('flash_batch20','flash_original_single')]
    for left,right in pairs:
        s,p=models[left];a,ap=models[right]
        boot=paired(y,s,a,p<=.05,ap<=.05,2026)
        stored_boot[(left,right)]=boot
        comparisons[f'{left}_minus_{right}']={name:{'point':results[left][name]-results[right][name],
            'ci95':np.quantile(boot[:,j],[.025,.975]).tolist()} for j,name in enumerate(names)}
    combined=None
    if 'flash_batch20' in models:
        old=json.loads((root/'crossfit_frontier_comparison_retrieved4_webp.json').read_text())
        images=np.load(root/'deepseek_flash_retrieved4_webp'/'holdout_predictions.npz')
        image_boot=[]
        for j,domain in enumerate(['hazelnut','zipper']):
            local_image=np.load(root/'crossfit_wrn448_k3_seed2026'/domain/'holdout_predictions.npz')
            pos={int(v):i for i,v in enumerate(local_image['indices'])}
            ii=np.array([pos[int(v.split(':')[1])] for v in images[domain+'_ids']])
            yy=images[domain+'_y'];assert np.array_equal(yy,local_image['y'][ii])
            image_boot.append(paired(yy,local_image['score'][ii],images[domain+'_score'],local_image['pvalue'][ii]<=.05,images[domain+'_pvalue']<=.05,2027+j))
        lm={name:float(np.mean([old['domains'][d]['crossfit'][name] for d in ['hazelnut','zipper']]+[results['local_k3'][name]])) for name in names}
        am={name:float(np.mean([old['domains'][d]['api'][name] for d in ['hazelnut','zipper']]+[results['flash_batch20'][name]])) for name in names}
        macro_boot=np.mean(image_boot+[stored_boot[('local_k3','flash_batch20')]],axis=0)
        combined={'coverage':2035,'local_equal_domain_macro':lm,'flash_equal_domain_macro':am,
            'difference_local_minus_flash':{name:{'point':lm[name]-am[name],'ci95':np.quantile(macro_boot[:,j],[.025,.975]).tolist()} for j,name in enumerate(names)},
            'scope':'Flash four-reference image answers reused; new Flash batch20 numeric answers. Same provider/model family, different per-modality prompts; exploratory protocol follow-up, not a new independent experiment or selected winner.'}
    output={'n_pairs':len(y),'domain':'thyroid numeric only','models':results,'paired_differences':comparisons,
        'flash_updated_multimodal_followup':combined,
        'plan_hashes':plans,'shared_cost_upper_usd':total_spend(),
        'bootstrap':'1000 paired class-stratified resamples; fixed training/calibration and batch responses; descriptive only. Correlation induced by API batches is not included in these intervals.',
        'limits':['Pro has no vision; non-thinking budget setting is not its default/high-effort maximum capability.',
                  'Local has 1562 normal core rows; API prompt has32 normal references. Unequal information budget.',
                  'Original official outcomes were observed before this follow-up; no independent confirmatory claim.',
                  'Batch context can affect scores. No formal row-wise conformal guarantee or clinical interpretation.']}
    save_json(root/'round6_numeric_comparison.json',output)
    print(json.dumps(output),flush=True)


if __name__=='__main__':main()
