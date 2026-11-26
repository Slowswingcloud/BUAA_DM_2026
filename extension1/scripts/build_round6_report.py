"""Maintain the existing process report from complete, matched saved outputs."""
import json
from collections import Counter
from common import BASE,save_json
from api_budget import total_spend


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    root=BASE/'results';comparison=read(root/'round6_numeric_comparison.json')
    assert 'flash_batch20' in comparison['models'],'Wait for complete matched control'
    experiments={}
    for folder in sorted(root.glob('deepseek_*')):
        path=folder/'responses.jsonl'
        if not path.exists():continue
        rows=[json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s]
        experiments[folder.name]={'attempts':len(rows),'valid_requests':sum(r['status']=='ok' for r in rows),
            'cost_upper_usd':sum(r['conservative_cost_usd'] for r in rows),
            'returned_models':dict(Counter(r['returned_model'] for r in rows if r.get('returned_model')))}
    save_json(root/'round6_api_cost_audit.json',{'experiments':experiments,'shared_total_upper_usd':total_spend(),'cap_usd':1.,'within_cap':total_spend()<=1})
    lines=['## 完整结果与解释（自动生成）','',f'共1933条相同官方记录，正常校准282条。全实验累计保守费用上界 **{total_spend():.6f} 美元**，包含所有历史探测与失败。','']
    labels={'local_k3':'本地固定三折','pro_batch20':'Pro 每批20行非思考','flash_batch20':'Flash 每批20行非思考','flash_original_single':'Flash 原单行协议'}
    for name,m in comparison['models'].items():
        tn,fp,fn,tp=m['confusion_matrix_tn_fp_fn_tp']
        lines.append(f'- **{labels[name]}**：AUROC {m["auroc"]:.4f}，AP {m["average_precision"]:.4f}，F1 {m["f1"]:.4f}；TP={tp}、FP={fp}、FN={fn}、TN={tn}。')
    lines += ['','相同批次的 Pro/Flash 比较隔离了本轮提示、参考数、分组和非思考设置；原单行 Flash 与批次方案之间还有协议差异，不能把差异全部解释为模型版本。']
    combined=comparison['flash_updated_multimodal_followup'];fm=combined['flash_equal_domain_macro']
    lines += ['',f'为不继续只引用旧表格协议较低的API宏F1，同时报告本轮Flash组合：复用既有四参考图像回答，表格使用本轮批次回答，完整2035样本的等域宏AUROC/AP/F1为 **{fm["auroc"]:.4f}/{fm["average_precision"]:.4f}/{fm["f1"]:.4f}**。本地仍为0.9909/0.9269/0.8793。该组合明确为后续协议，不替换原预登记研究，也不是单个Pro多模态结果。']
    for model in ['pro','flash']:
        report=read(root/f'deepseek_{model}_batch20_complete'/'comparison_results.json');assert report['full_coverage']
        sensitivity=report['batch_order_sensitivity']
        lines.append(f'{model} 开发诊断：20条排列对照最大分数变化 {sensitivity["permuted"]["max_absolute_score_change"]:.3f}；10条批次/单行对照最大变化 {sensitivity["single"]["max_absolute_score_change"]:.3f}。这支持明确保留批次依赖限制，而非声称分数完全独立。')
    lines += ['','本地减Pro的1000次按类别分层配对bootstrap描述性区间：','']
    for metric,info in comparison['paired_differences']['local_k3_minus_pro_batch20'].items():
        lo,hi=info['ci95'];lines.append(f'- {metric}：点差 {info["point"]:+.4f}，95%区间 [{lo:+.4f}, {hi:+.4f}]。')
    lines += ['','区间固定了训练、校准和已生成的批次回答，不包含重新分组查询、训练和多轮探索的不确定性；本轮不是新的独立测试。Pro只有数值任务结果，不能把它与旧Flash图像拼接后声称单个Pro模型完成了多模态检测。',
              '','默认本地模型保持不变。当前证据支持本题与已测协议下的竞争力；较强模型名称并不保证在少量正常参考、匿名六维数值和受限非思考预算下更高的异常检测性能，也不支持全面领先所有前沿模型。']
    path=BASE/'docs'/'round6-api-followup.md';text=path.read_text(encoding='utf-8').split('## 完整结果与解释（自动生成）')[0].rstrip()+'\n\n'+'\n'.join(lines)+'\n'
    path.write_text(text,encoding='utf-8');print(path,flush=True)


if __name__=='__main__':main()
