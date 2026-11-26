"""Pair predictions on exactly the same official test samples, with uncertainty."""
import json
import argparse
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from common import BASE, save_json, metrics


def binary_values(y,pred):
    tp=np.sum((y==1)&pred)
    fp=np.sum((y==0)&pred)
    fn=np.sum((y==1)&(~pred))
    tn=np.sum((y==0)&(~pred))
    return (2*tp/max(2*tp+fp+fn,1),.5*(tp/max(tp+fn,1)+tn/max(tn+fp,1)))


def paired(y,local,api,local_pred,api_pred,seed,n=1000):
    rng=np.random.default_rng(seed)
    normal,abnormal=np.flatnonzero(y==0),np.flatnonzero(y==1)
    values=[]
    for _ in range(n):
        idx=np.r_[rng.choice(normal,len(normal),replace=True),rng.choice(abnormal,len(abnormal),replace=True)]
        yy=y[idx]
        f1l,bal= binary_values(yy,local_pred[idx])
        f1a,baa= binary_values(yy,api_pred[idx])
        values.append([roc_auc_score(yy,local[idx])-roc_auc_score(yy,api[idx]),
                       average_precision_score(yy,local[idx])-average_precision_score(yy,api[idx]),
                       f1l-f1a,bal-baa])
    return np.asarray(values)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--image-size',type=int,choices=[224,448],default=224)
    parser.add_argument('--api-experiment',choices=['deepseek_flash','deepseek_flash_retrieved4_webp'],default='deepseek_flash')
    args=parser.parse_args()
    r=BASE/'results'
    api_report=json.loads((r/args.api_experiment/'comparison_results.json').read_text())
    if not api_report['full_coverage']:
        raise RuntimeError('Full API holdout coverage is required for the main comparison')
    api=np.load(r/args.api_experiment/'holdout_predictions.npz')
    manifest=json.loads((r/'image_manifest.json').read_text())
    results={}
    bootstraps=[]
    names=['auroc','average_precision','f1','balanced_accuracy']
    for n,domain in enumerate(['hazelnut','zipper','thyroid']):
        ids=api[domain+'_ids']
        y=api[domain+'_y']
        a=api[domain+'_score']
        ap=api[domain+'_pvalue']
        if domain=='thyroid':
            source=r/'tabular_round2_seed2026'
            local=np.load(source/'holdout_predictions.npz')
            ii=np.array([int(v.split(':')[1]) for v in ids])
            s=local['selected_score'][ii]
            pv=local['selected_pvalue'][ii]
            expected=local['y'][ii]
        else:
            source=r/f'images_wide_resnet50_2_{args.image_size}_seed2026'/domain
            local=np.load(source/'holdout_predictions.npz')
            frozen=json.loads((source/'holdout_results.json').read_text())
            name=frozen['selected_labelled_validation']['name']
            positions={str(v):i for i,v in enumerate(local['ids'])}
            ii=np.array([positions[manifest[int(v.split(':')[1])]['id']] for v in ids])
            s=local[name][ii]
            pv=local['selected_pvalue'][ii]
            expected=local['y'][ii]
        assert np.array_equal(y,expected),'Prediction IDs/labels are not aligned'
        ml,ma=metrics(y,s,pv),metrics(y,a,ap)
        samples=paired(y,s,a,pv<=.05,ap<=.05,2026+n)
        bootstraps.append(samples)
        results[domain]={'local':ml,'deepseek_flash':ma,'paired_difference_local_minus_api':{
            name:{'point':ml[name]-ma[name],'ci95':np.quantile(samples[:,j],[.025,.975]).tolist()}
            for j,name in enumerate(names)},'n_pairs':len(y)}
        if domain!='thyroid' and args.api_experiment=='deepseek_flash':
            one=np.load(r/'one_reference_local'/f'{domain}_predictions.npz')
            positions={int(v):i for i,v in enumerate(one['indices'])}
            oi=np.array([positions[int(v.split(':')[1])] for v in ids])
            results[domain]['same_reference_local']=metrics(y,one['score'][oi],one['pvalue'][oi])
    macro={who:{name:float(np.mean([v[who][name] for v in results.values()])) for name in names}
           for who in ['local','deepseek_flash']}
    mb=np.mean(bootstraps,axis=0)
    macro_diff={name:{'point':macro['local'][name]-macro['deepseek_flash'][name],
                      'ci95':np.quantile(mb[:,j],[.025,.975]).tolist()} for j,name in enumerate(names)}
    summary={'domains':results,'equal_domain_macro':macro,'macro_difference_local_minus_api':macro_diff,
             'image_size':args.image_size,
             'study_status':('exploratory retrieved-reference follow-up; original official test already observed; no new independent test' if args.api_experiment!='deepseek_flash' else 'initial pre-registered main comparison' if args.image_size==224 else 'exploratory resolution follow-up; initial local test already observed; architecture frozen from train development before API score aggregation'),
             'coverage':'all 2035 official test samples, matched by original sample ID',
             'bootstrap':'1000 paired stratified empirical resamples per domain; fixed training and calibration; descriptive intervals',
             'training_information':('local primary images use 140 normal references and train anomaly validation; API uses one normal reference; table local uses more normal records than API context' if args.api_experiment=='deepseek_flash' else 'local primary images use 140 normal references and train anomaly validation; API retrieves four normal images from the same 140-image gallery with fixed WRN224 global features; local uses WRN448 when requested; table API reuses original 32-reference prompt results. Gallery access matched, context and use of anomaly validation differ.'),
             'api_experiment':args.api_experiment,
             'api_plan_hash':api_report['plan_hash'],
             'cost_upper_usd':api_report['conservative_cost_usd'],
             'scope':'This verifies performance against the tested current DeepSeek Flash API and the separately evaluated AnomalyVFM-CLIP; it does not certify superiority to every frontier model or all datasets.'}
    filename='frontier_paired_comparison.json' if args.image_size==224 else f'frontier_paired_comparison_{args.image_size}.json'
    if args.api_experiment!='deepseek_flash':
        filename=f'frontier_paired_comparison_{args.image_size}_retrieved4_webp.json'
    save_json(r/filename,summary)
    print(json.dumps({'equal_domain_macro':macro,'macro_difference_local_minus_api':macro_diff,
                      'cost_upper_usd':summary['cost_upper_usd']},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
