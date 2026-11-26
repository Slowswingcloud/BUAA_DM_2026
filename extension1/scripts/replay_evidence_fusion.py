"""Replay the published score-evidence matrices without API calls or joblib.

This checks score-level experimental reproducibility. It does not re-extract
images or recreate the original140-image local model.
"""
import argparse
import json
import re
import numpy as np
from common import BASE,save_json,NormalCalibrator,metrics
from evidence_fusion import select_weight,blend


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--tag',default='reproduction');args=parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.tag):raise ValueError('Unsafe output tag')
    source=BASE/'results/api_local_evidence_fusion';destination=BASE/'results'/f'api_local_fusion_replay_{args.tag}'
    if destination.exists():raise RuntimeError('Use a fresh replay tag')
    plan=json.loads((source/'frozen_plan.json').read_text(encoding='utf-8'))
    expected=json.loads((source/'holdout_results.json').read_text(encoding='utf-8'))
    domains=['hazelnut','zipper','thyroid'];development={d:np.load(source/f'{d}_development_evidence.npz') for d in domains}
    choice=select_weight(development,plan['api_weights'])
    assert choice['selected_api_weight']==expected['selected_api_weight']
    checks=[];destination.mkdir(parents=True)
    for weight in plan['api_weights']:
        for domain in domains:
            cal=np.load(source/f'{domain}_calibration_evidence.npz');hold=np.load(source/f'{domain}_holdout_evidence.npz')
            norm=choice['normalizers'][domain];score=blend(hold['score'],norm,weight)
            p=NormalCalibrator().fit(blend(cal['score'],norm,weight)).p_values(score)
            old=np.load(source/f'{domain}_weight{weight:g}_predictions.npz')
            assert np.array_equal(hold['ids'],old['ids']) and np.array_equal(hold['y'],old['y'])
            np.testing.assert_allclose(score,old['score'],rtol=1e-12,atol=1e-12);np.testing.assert_array_equal(p,old['pvalue'])
            actual=metrics(hold['y'],score,p)
            for name in ['auroc','average_precision','f1']:
                assert abs(actual[name]-expected['results'][str(weight)]['domains'][domain][name])<1e-12
            checks.append({'domain':domain,'api_weight':weight,'n':len(score),'same_decisions':bool(np.array_equal(p<=.05,old['pvalue']<=.05))})
    report={'passed':True,'plan_hash':plan['plan_hash'],'selected_api_weight':choice['selected_api_weight'],'checks':checks,
            'api_calls':0,'ignored_fitted_models_required':False,'scope':'Published local/API score evidence replay only; no fresh image feature extraction or raw-query API inference.'}
    save_json(destination/'verification.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
