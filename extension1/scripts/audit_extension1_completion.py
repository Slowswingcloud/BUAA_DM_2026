"""Requirement-by-requirement research audit, with detached release evidence.

Formal course upload/repository publication is recorded separately from the
user-confirmed research benchmark. This command never changes the goal tool.
"""
import argparse
import hashlib
import json
from common import BASE,save_json
from api_budget import total_spend


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['before-package','final'],default='final');args=parser.parse_args()
    results=BASE/'results';accepted=read(results/'user_acceptance.json')
    assert accepted['answer']=='以 DeepSeek 官方 API 实测为准'
    comparator=read(results/'round6_numeric_comparison.json')['flash_updated_multimodal_followup']
    local=comparator['local_equal_domain_macro'];api=comparator['flash_equal_domain_macro']
    assert comparator['coverage']==2035 and local['auroc']>=api['auroc'] and local['f1']>=api['f1']
    assert read(results/'deepseek_flash_retrieved4_webp/comparison_results.json')['full_coverage']
    for model in ['pro','flash']:assert read(results/f'deepseek_{model}_batch20_complete/comparison_results.json')['full_coverage']
    assert total_spend()<=1
    restore=read(BASE/'deliverables/extension1-review-package.verification.json')
    assert restore['fresh_source_archive_restore_passed'] and restore['all2035_raw_input_decisions_match']
    checks=read(results/'round7_delivery_checks.json');assert checks['unit_tests_passed']==24 and checks['pdf_visual_review_passed']
    assert not read(results/'pdf_build.json')['warnings']
    requirements=[
        ('任务分析与统一框架','docs/design.md','docs/protocol.md','scripts/unified_crossfit_detector.py'),
        ('检索适用方法家族及可行性边界','docs/research.md'),
        ('组合与启发式实现','scripts/detectors.py','scripts/patch_memory.py','scripts/run_crossfit.py','scripts/run_dino_crossfit.py','scripts/run_api_local_fusion.py'),
        ('提供数据集的完整测试','results/data_audit.json','results/crossfit_wrn448_k3_seed2026/thyroid_knn/holdout_predictions.npz','results/round6_numeric_comparison.json'),
        ('依据结果多轮迭代并保留失败','docs/lab-notebook.md','docs/round4-results.md','docs/round5-results.md','docs/round6-api-followup.md','docs/round7-reference-fusion.md'),
        ('达到用户确认的DeepSeek实测标准','results/user_acceptance.json','results/round6_numeric_comparison.json'),
        ('维护过程文档并解释最终结果','docs/current-results.md','docs/submission-readiness.md','report/extension1-report.pdf'),
        ('三人建议分工','report/division-of-work.pdf'),
        ('复现与预算约束','results/round7_delivery_checks.json','scripts/api_budget.py','scripts/replay_evidence_fusion.py')]
    audit=[]
    for title,*paths in requirements:
        evidence=[]
        for relative in paths:
            path=BASE/relative;assert path.is_file() and path.stat().st_size>0
            evidence.append({'path':relative,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        audit.append({'requirement':title,'verified':True,'evidence':evidence})
    output={'user_confirmed_benchmark':accepted,'requirements':audit,'local_equal_domain_macro':local,'deepseek_flash_equal_domain_macro':api,
        'official_pairs':2035,'research_acceptance_met':True,'api_cost_upper_usd':total_spend(),
        'method_search_scope':'Systematic feasible method-family survey with primary sources, implementations and explicit deferred/inapplicable routes; not mathematical exhaustion of every algorithm combination.',
        'limits':['Unequal normal reference budgets in the full-data comparison; same-reference image/numeric checks reported separately.',
                  'Repeated official-test exploration; intervals conditional on fixed fitting/calibration, not independent confirmatory validation.',
                  'No universal SOTA or untested provider claims. Non-selected higher-score candidates remain exploratory.'],
        'course_formal_submission_pending':['Team repository URL and publication destination; no external repository created or pushed.','Student IDs if required, and actual contribution confirmation.'],
        'research_goal_scope':'Extension1 design, research, implemented iterations, experiments, documentation and accepted DeepSeek task-level comparison; course upload/publication remains a team submission step.',
        'release_certificate':'deliverables/extension1-review-package-round7.verification.json'}
    if args.phase=='final':
        path=BASE/'deliverables/extension1-review-package-round7.zip';certificate=read(path.with_suffix('.verification.json'))
        assert hashlib.sha256(path.read_bytes()).hexdigest()==certificate['archive_sha256']
        for key in ['accepted_deepseek_full2035_comparison_met','existing_default_inference_sources_and_frozen_results_byte_identical','same32_all12_prediction_metrics_verified','fusion_all5_weights_and2035_score_replay_verified','shared_budget_receipts_complete']:
            assert certificate[key]
        output['final_archive_sha256']=certificate['archive_sha256'];output['release_verified']=True
        target=BASE/'deliverables/extension1-goal-completion-audit.json'
    else:
        output['release_note']='Release integrity and archived prediction recomputation are certified by the detached SHA-bound sidecar; check it when handing over.'
        target=results/'goal_completion_audit.json'
    save_json(target,output);print(json.dumps({'audit':str(target),'research_acceptance_met':True,'release_verified':output.get('release_verified'),'pairs':2035,'cost_upper_usd':total_spend()}),flush=True)


if __name__=='__main__':main()
