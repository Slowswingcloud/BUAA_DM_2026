"""Verify an updated archive against its certified default-pipeline baseline.

This is source/result identity plus API result validation, not a second clean
GPU extraction. The original clean-restore certificate remains SHA-bound.
"""
import hashlib
import argparse
import io
import json
import math
import zipfile
import numpy as np
from common import BASE,metrics,save_json,NormalCalibrator
from api_budget import total_spend
from batched_numeric_protocol import unique_stage_scores
from evidence_fusion import select_weight,blend


BASE_SHA='3ff2ad374a9deac4c2b84073fc5f71d80d31c64e69adcf737affdee8e9d12ca3'
ALLOWED_CHANGED={f'extension1/{s}' for s in [
    'docs/current-results.md','docs/lab-notebook.md','docs/submission-readiness.md','docs/api-comparison.md','docs/research.md','README.md',
    'report/extension1-report.pdf','report/latex/extension1-report.tex',
    'results/events.jsonl','results/pdf_build.json','results/round5_delivery_checks.json','results/goal_completion_audit.json',
    'scripts/build_pdf_report.py','scripts/package_submission.py']}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--archive-name',default='extension1-review-package-round6.zip');args=parser.parse_args()
    if '/' in args.archive_name or '\\' in args.archive_name or not args.archive_name.endswith('.zip'):raise ValueError('Use a ZIP basename')
    folder=BASE/'deliverables';baseline=folder/'extension1-review-package.zip'
    target=folder/args.archive_name
    assert hashlib.sha256(baseline.read_bytes()).hexdigest()==BASE_SHA
    certificate=json.loads((folder/'extension1-review-package.verification.json').read_text())
    assert certificate['archive_sha256']==BASE_SHA and certificate['all2035_raw_input_decisions_match']
    with zipfile.ZipFile(baseline) as old,zipfile.ZipFile(target) as new:
        assert new.testzip() is None
        assert len(new.namelist())==len(set(new.namelist()))
        assert set(old.namelist())<=set(new.namelist())
        changes=[n for n in old.namelist() if old.read(n)!=new.read(n)]
        assert set(changes)<=ALLOWED_CHANGED,changes
        assert not any('..' in n.split('/') or n.startswith(('/','\\')) or n.endswith(('.env','.joblib','.pth','.npy','.safetensors')) for n in new.namelist())
        # Read budget directly from the delivered archive, including interrupted
        # attempts reserved once, exactly as api_budget.total_spend does.
        archive_cost=0.;receipt_folders=set(n.rsplit('/',1)[0] for n in new.namelist() if n.startswith('extension1/results/deepseek_') and n.endswith(('/responses.jsonl','/attempts.jsonl')))
        for prefix in receipt_folders:
            def rows(name):
                path=prefix+'/'+name
                return [json.loads(s) for s in new.read(path).decode('utf-8').splitlines() if s] if path in new.namelist() else []
            responses=rows('responses.jsonl');finished={r.get('attempt_id') for r in responses}
            archive_cost+=sum(r['conservative_cost_usd'] for r in responses)
            archive_cost+=sum(r['reserved_cost_usd'] for r in rows('attempts.jsonl') if r['attempt_id'] not in finished)
        assert math.isclose(archive_cost,total_spend(),abs_tol=1e-10) and archive_cost<=1
        coverage={};plans=[]
        for model in ['pro','flash']:
            prefix=f'extension1/results/deepseek_{model}_batch20_complete/'
            report=json.loads(new.read(prefix+'comparison_results.json'));assert report['full_coverage']
            responses=[json.loads(s) for s in new.read(prefix+'responses.jsonl').decode('utf-8').splitlines()]
            assert len(unique_stage_scores(responses,'holdout'))==1933
            assert len(unique_stage_scores(responses,'calibration'))==282
            data=np.load(io.BytesIO(new.read(prefix+'holdout_predictions.npz')))
            assert set(data['indices'].tolist())==set(range(1933))
            recomputed=metrics(data['y'],data['score'],data['pvalue'])
            for name in ['auroc','average_precision','f1','balanced_accuracy']:
                assert math.isclose(recomputed[name],report['valid_samples_only'][name],abs_tol=1e-12)
            plans.append(json.loads(new.read(prefix+'frozen_plan.json')))
            coverage[model]={'test':1933,'normal_calibration':282,'metrics_recomputed':True}
        for key in ['system','tasks','table_reference_train_rows','table_mean','table_scale','thinking','max_tokens']:
            assert plans[0][key]==plans[1][key]
        # Recompute the user's accepted full multimodal comparison from the
        # actual archived per-sample predictions, rather than trusting a summary.
        old_api=np.load(io.BytesIO(new.read('extension1/results/deepseek_flash_retrieved4_webp/holdout_predictions.npz')))
        new_table=np.load(io.BytesIO(new.read('extension1/results/deepseek_flash_batch20_complete/holdout_predictions.npz')))
        domain_metrics={};n_pairs=0
        for domain in ['hazelnut','zipper','thyroid']:
            suffix='thyroid_knn' if domain=='thyroid' else domain
            local=np.load(io.BytesIO(new.read(f'extension1/results/crossfit_wrn448_k3_seed2026/{suffix}/holdout_predictions.npz')))
            if domain=='thyroid':ids=new_table['indices'];y=new_table['y'];s=new_table['score'];p=new_table['pvalue']
            else:
                ids=np.array([int(v.split(':')[1]) for v in old_api[domain+'_ids']]);y=old_api[domain+'_y'];s=old_api[domain+'_score'];p=old_api[domain+'_pvalue']
            positions={int(v):i for i,v in enumerate(local['indices'])};ii=np.array([positions[int(v)] for v in ids])
            np.testing.assert_array_equal(y,local['y'][ii]);n_pairs+=len(y)
            domain_metrics[domain]={'local':metrics(y,local['score'][ii],local['pvalue'][ii]),'flash':metrics(y,s,p)}
        assert n_pairs==2035
        macro={who:{k:float(np.mean([m[who][k] for m in domain_metrics.values()])) for k in ['auroc','average_precision','f1','balanced_accuracy']} for who in ['local','flash']}
        saved=json.loads(new.read('extension1/results/round6_numeric_comparison.json'))['flash_updated_multimodal_followup']
        for who,key in [('local','local_equal_domain_macro'),('flash','flash_equal_domain_macro')]:
            for k,v in macro[who].items():assert abs(v-saved[key][k])<1e-12
        accepted_comparison=macro['local']['auroc']>=macro['flash']['auroc'] and macro['local']['f1']>=macro['flash']['f1']
        assert accepted_comparison
        fusion_verified=False;same32_verified=False
        prefix='extension1/results/api_local_evidence_fusion/'
        if prefix+'holdout_results.json' in new.namelist():
            plan=json.loads(new.read(prefix+'frozen_plan.json'));expected=json.loads(new.read(prefix+'holdout_results.json'))
            domains=['hazelnut','zipper','thyroid']
            development={d:np.load(io.BytesIO(new.read(prefix+f'{d}_development_evidence.npz'))) for d in domains}
            choice=select_weight(development,plan['api_weights']);assert choice['selected_api_weight']==expected['selected_api_weight']
            assert sum(len(np.load(io.BytesIO(new.read(prefix+f'{d}_holdout_evidence.npz')))['ids']) for d in domains)==2035
            for weight in plan['api_weights']:
                for domain in domains:
                    cal=np.load(io.BytesIO(new.read(prefix+f'{domain}_calibration_evidence.npz')))
                    hold=np.load(io.BytesIO(new.read(prefix+f'{domain}_holdout_evidence.npz')))
                    norm=choice['normalizers'][domain];score=blend(hold['score'],norm,weight)
                    p=NormalCalibrator().fit(blend(cal['score'],norm,weight)).p_values(score)
                    old_prediction=np.load(io.BytesIO(new.read(prefix+f'{domain}_weight{weight:g}_predictions.npz')))
                    np.testing.assert_allclose(score,old_prediction['score'],rtol=1e-12,atol=1e-12)
                    np.testing.assert_array_equal(p,old_prediction['pvalue'])
            fusion_verified=True
        prefix='extension1/results/same32_numeric_reference/'
        if prefix+'comparison_results.json' in new.namelist():
            plan=json.loads(new.read(prefix+'frozen_plan.json'));expected=json.loads(new.read(prefix+'comparison_results.json'))
            assert plan['reference_train_rows']==plans[0]['table_reference_train_rows']
            assert plan['mean']==plans[0]['table_mean'] and plan['scale']==plans[0]['table_scale']
            for name,result in expected['results'].items():
                prediction=np.load(io.BytesIO(new.read(prefix+name+'_predictions.npz')))
                assert len(prediction['y'])==1933 and len(prediction['calibration_score'])==282
                actual=metrics(prediction['y'],prediction['score'],prediction['pvalue'])
                for key in ['auroc','average_precision','f1']:assert abs(actual[key]-result['alpha005'][key])<1e-12
            same32_verified=True
    report={'archive_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'baseline_sha256':BASE_SHA,
        'zip_crc_verified':True,'existing_default_inference_sources_and_frozen_results_byte_identical':True,
        'changed_baseline_entries':changes,'new_clean_gpu_restore_performed':False,
        'default_restore_evidence':'Unchanged default code, frozen selection/results and requirements relative to SHA-bound clean-restored baseline; new work only adds API experiments and updates report/packaging.',
        'api_full_coverage':coverage,'matched_pro_flash_protocol_verified':True,
        'accepted_deepseek_full2035_comparison_met':accepted_comparison,'recomputed_equal_domain_macro':macro,
        'same32_all12_prediction_metrics_verified':same32_verified,
        'fusion_all5_weights_and2035_score_replay_verified':fusion_verified,
        'delivered_budget_receipts_sum_usd':archive_cost,'shared_budget_receipts_complete':True,
        'scope':'Does not extend the original same-environment clean GPU restoration claim to all hardware, or to non-default exploratory detectors.'}
    save_json(target.with_suffix('.verification.json'),report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
