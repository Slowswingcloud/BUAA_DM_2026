"""Maintain process documentation and scientific plots for controlled follow-up."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import BASE,save_json
from api_budget import total_spend


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    same=read(BASE/'results/same32_numeric_reference/comparison_results.json')
    fusion=read(BASE/'results/api_local_evidence_fusion/holdout_results.json')
    selection=read(BASE/'results/api_local_evidence_fusion/development_selection.json')
    primary=same['results'][same['primary']]['alpha005'];chosen=fusion['results'][str(fusion['selected_api_weight'])]['macro']
    sizes=np.array([int(v) for v in same['reference_size_curve']]);weights=[float(w) for w in fusion['results']]
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.8),layout='constrained')
    ax=axes[0]
    for metric,label,style in [('auroc','AUROC','-o'),('average_precision','AP','-s'),('f1','F1 at alpha=0.05','-^')]:
        ax.plot(sizes,[same['reference_size_curve'][str(n)][metric] for n in sizes],style,label=label,markersize=4)
    ax.set_xscale('log',base=2);ticks=[32,64,128,256,512,1280];ax.set_xticks(ticks,[str(n) for n in ticks],rotation=35)
    ax.set(xlabel='Normal reference rows (count)',ylabel='Metric (fraction)',ylim=(.5,1.02),title='Fixed 1NN: normal reference count')
    ax.grid(alpha=.2);ax.legend(fontsize=8)
    ax=axes[1]
    ax.plot(weights,[r['macro']['auroc'] for r in selection['development_results']],'-o',label='Development macro AUROC')
    ax.plot(weights,[fusion['results'][str(w)]['macro']['f1'] for w in weights],'-s',label='Official macro F1 at alpha=0.05')
    ax.axvline(fusion['selected_api_weight'],color='.4',linestyle=':',label='Development-selected weight')
    ax.set(xlabel='API evidence weight (fraction)',ylabel='Equal-domain metric (fraction)',ylim=(.8,1.02),title='Shared local/API evidence fusion')
    ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Exploratory follow-up; all registered settings retained',fontsize=11)
    fig.text(.5,-.035,'Source: course official holdout, thyroid n=1933; fusion 3 domains n=2035. Training-only weight selection. 2026-11-26.',ha='center',fontsize=8)
    path=BASE/'report/figures/round7_reference_and_fusion.png';fig.savefig(path,dpi=170,bbox_inches='tight');plt.close(fig)
    lines=['# 第七轮：参考预算与本地/API证据组合','',
        '本轮不增加API调用，全部复用已完整回收的回答。它补查比较的解释边界，并尝试两类专家证据组合；原默认三折方案不变。原官方测试已观察，所以所有结果均为探索，不能当作独立确认研究。','',
        '## 同32正常参考的数值对照','',
        '本地精确使用API提示中同一32条正常记录、相同正常训练均值/标准差和三位小数，使用同282条独立正常校准与1933条测试。实现与实际API请求构造器逐值核对通过；不是重新从32条记录拟合另一个尺度。图像与表格仍无样本配对。','',
        '主设置事先固定为1NN，延续默认近邻原则；另登记k=5/10、局部半径、LOF10和收缩协方差，以及未舍入浮点敏感性。所有12配置保留，不按官方测试倒换主设置。其他正常数据生成的合成异常仅用于诊断，不选择32条参考模型或其参数。','',
        f'- 同32参考主1NN：AUROC {primary["auroc"]:.4f}，AP {primary["average_precision"]:.4f}，F1 {primary["f1"]:.4f}，FP89/FN17。',
        '- 相同批次Flash：AUROC0.9651，AP0.6166，F1为0.6286，FP50/FN28。Pro为0.9459/0.5059/0.5643，FP79/FN26。',
        '- 本地减Flash的AUROC条件区间跨零，F1点差为-0.0363、区间也跨零；不能称为同预算下全面胜出。AP条件区间为正，但不校正多轮探索和批次依赖。',
        '- k=5、k=10敏感性F1分别0.6484、0.6614，属于固定消融，不是开发集选中模型，不能按测试最高值替换主设置。',
        '- 三位小数与完整浮点的12个结果均保留，当前各对应设置的F1相同；本轮差异并非舍入精度解释。','',
        '## 参考数不保证F1单调改善','',
        '固定相同标准化、k=1、正常校准、阈值，先用API32条，再按预定随机排列扩展至64、128、256、512、1024、1280条；逐点报告。该扩展是另一信息预算条件，不能叫同32参考。','']
    for n,m in same['reference_size_curve'].items():lines.append(f'- N={n}：AUROC {m["auroc"]:.4f}，AP {m["average_precision"]:.4f}，F1 {m["f1"]:.4f}。')
    lines += ['','增加参考时，正常和异常查询的最近邻距离都可能缩小，正常校准阈值也会移动；F1不必单调增加。不能把三折完整方案优势简单归结为“多给正常样本”这一因素，也不能选择曲线测试最高点当作新默认。','',
        '## 本地与API证据融合','',
        '将每个域的本地/API分数两列，用10条正常开发样本的中位数和IQR归一化后作asinh变换，比较API权重0、0.25、0.5、0.75、1。三域共用一个权重，由等域开发AUROC、AP和较低API权重依次决胜；选择函数不接收校准或官方测试数据。选中后才生成正常校准证据、正式评估。','',
        '为防校准泄漏，本地图像使用原140正常拟合集，表格使用1280正常拟合集；与API共享的30/282校准记录不参与这些本地模型拟合。没有把含API校准图的170图三折默认模型直接拿来重校准。此融合实验的本地端点因此不是当前默认K3模型。','',
        f'开发选择API权重为 **{fusion["selected_api_weight"]:g}**，对应测试宏AUROC/AP/F1为 **{chosen["auroc"]:.4f}/{chosen["average_precision"]:.4f}/{chosen["f1"]:.4f}**。没有证据支持按开发选择将API融合纳入默认。','']
    for weight,r in fusion['results'].items():
        m=r['macro'];lines.append(f'- API权重{float(weight):g}：宏AUROC {m["auroc"]:.4f}，AP {m["average_precision"]:.4f}，F1 {m["f1"]:.4f}。')
    lines += ['','权重0.5的测试F1=0.8807略高于默认0.8793，但它没有被开发选择，也不能据此声称统计显著改善。完整端点API宏指标与第六轮更新Flash逐值相符。拉链API正常开发分数IQR为零，按既定1e-8下限处理，说明离散API分数的尺度估计值得另行研究；未按测试表现修改公式。','',
        '训练合成异常与真实异常可能不同，且开发AUROC不直接优化校准阈值F1。本轮再次显示验证目标与测试目标的失配；这不是把测试集改作验证集的理由。','',
        '## 重放与范围','',
        '`replay_evidence_fusion.py --tag 一个新后缀`只读取已发布的小型证据矩阵，无需密钥或被忽略的模型，重做开发选择、全部五权重与三域校准决策，并核对原结果。此核验是分数层重放，不是从原图重新提取特征或重新训练140图专家。原默认K3的端到端恢复证据保持原哈希绑定。','',
        '同32参考估计器的精确1NN、批次不变性、实际API数值一致性及融合端点排名、开发选择约束都通过测试。扩展后的24项测试通过。本轮没有实现DIF；作者源码路径的批次标准化与归纳部署要求差异记录在research.md，不把调研当作已完成实测。','',
        f'全项目累计API保守费用仍为 **{total_spend():.6f}美元**。本题已测设置下的竞争力有证据，普遍前沿领先、新独立测试与所有可行方法穷尽仍不由本轮证明。','',
        '![参考数与融合结果](../report/figures/round7_reference_and_fusion.png)','']
    (BASE/'docs/round7-reference-fusion.md').write_text('\n'.join(lines),encoding='utf-8')
    save_json(BASE/'results/round7_summary.json',{'same32_primary':primary,'same32_api':same['api'],'fusion_selected_api_weight':fusion['selected_api_weight'],'fusion_selected_macro':chosen,
        'fusion_all_macros':{w:r['macro'] for w,r in fusion['results'].items()},'official_samples':2035,'new_api_calls':0,'cost_upper_usd':total_spend(),'default_changed':False,
        'evidence_replay_scope':'score-level; no new raw-image GPU extraction'})
    print(BASE/'docs/round7-reference-fusion.md',flush=True)


if __name__=='__main__':main()
