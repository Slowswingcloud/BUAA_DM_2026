"""Same-sample paired intervals for the fixed K3 follow-up and API comparator."""
import argparse
import json
import numpy as np
from common import BASE,save_json,metrics
from compare_frontier import paired


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--api-experiment',choices=['deepseek_flash','deepseek_flash_retrieved4_webp'],default='deepseek_flash')
    args=parser.parse_args()
    root=BASE/'results'
    folder=root/args.api_experiment
    report=json.loads((folder/'comparison_results.json').read_text())
    assert report['full_coverage']
    api=np.load(folder/'holdout_predictions.npz')
    experiment=root/'crossfit_wrn448_k3_seed2026'
    names=['auroc','average_precision','f1','balanced_accuracy']
    results={};boots=[]
    for j,domain in enumerate(['hazelnut','zipper','thyroid']):
        source=experiment/('thyroid_knn' if domain=='thyroid' else domain)
        local=np.load(source/'holdout_predictions.npz')
        positions={int(index):i for i,index in enumerate(local['indices'])}
        ids=api[domain+'_ids']
        ii=np.array([positions[int(v.split(':')[1])] for v in ids])
        y=api[domain+'_y'];s=local['score'][ii];p=local['pvalue'][ii]
        assert np.array_equal(y,local['y'][ii])
        a=api[domain+'_score'];ap=api[domain+'_pvalue']
        lm=metrics(y,s,p);am=metrics(y,a,ap)
        bootstrap=paired(y,s,a,p<=.05,ap<=.05,2026+j)
        boots.append(bootstrap)
        results[domain]={'crossfit':lm,'api':am,'n_pairs':len(y),
                         'paired_difference':{name:{'point':lm[name]-am[name],
                          'ci95':np.quantile(bootstrap[:,n],[.025,.975]).tolist()} for n,name in enumerate(names)}}
    macro={who:{name:float(np.mean([r[who][name] for r in results.values()])) for name in names}
           for who in ['crossfit','api']}
    bootstrap=np.mean(boots,axis=0)
    output={'domains':results,'equal_domain_macro':macro,
            'macro_difference':{name:{'point':macro['crossfit'][name]-macro['api'][name],
               'ci95':np.quantile(bootstrap[:,n],[.025,.975]).tolist()} for n,name in enumerate(names)},
            'study_status':'fixed K=3 normal-only shared nearest-neighbour follow-up; original holdout observed before design; descriptive intervals conditional on fitted models, no correction for exploration',
            'information_budget':'crossfit each-fold image fit 113/114 normals; union train/cal170; API4 gallery140 or API1 single normal; thyroid local1562 normal core vs32 prompt reference rows. This is a task-performance comparison with unequal context, not an isolated architecture experiment.',
            'api_experiment':args.api_experiment,'api_plan_hash':report['plan_hash'],
            'crossfit_plan_hash':json.loads((experiment/'plan.json').read_text())['plan_hash'],
            'bootstrap':'1000 paired stratified sample resamples per domain; equal-domain macro'}
    suffix='single' if args.api_experiment=='deepseek_flash' else 'retrieved4_webp'
    save_json(root/f'crossfit_frontier_comparison_{suffix}.json',output)
    print(json.dumps({'macro':macro,'difference':output['macro_difference']}),flush=True)


if __name__=='__main__':
    main()
