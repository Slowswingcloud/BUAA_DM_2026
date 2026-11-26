"""Budget-matched comparisons and failed follow-ups; never promote test winners."""
import json
from pathlib import Path
import joblib
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import BASE,save_json
from api_budget import total_spend


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    root=BASE/'results'
    four=read(root/'four_reference_local'/'comparison_results.json')
    variation=read(root/'four_reference_variation'/'holdout_results.json')
    density_folder=root/'density_crossfit_multisplit'
    density=read(density_folder/'holdout_results.json');freeze=read(density_folder/'freeze.json')
    example=read(root/'unified_example_classifier'/'holdout_results.json')
    full=read(root/'full_conformal_normality'/'holdout_results.json')
    issues=[]
    for path in density_folder.glob('seed*/fold*.joblib'):
        for name,info in joblib.load(path)['models'].items():
            model=getattr(info.get('model'),'model',None)
            if model is not None and hasattr(model,'converged_') and not model.converged_:
                issues.append({'fold_file':path.relative_to(BASE).as_posix(),'candidate':name,'iterations':int(model.n_iter_)})
    selected=set(density['registered_selectors'].values())
    audit={'nonconverged':issues,'selected_candidates_affected':any(r['candidate'] in selected for r in issues)}
    assert not audit['selected_candidates_affected']
    save_json(density_folder/'numerical_audit.json',audit)
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    labels=['Flash 4 ref','WRN224 4 ref','WRN448 4 ref','DINO448 4 ref']
    macro=[next(iter(four['recipes'].values()))['image_equal_domain_macro']['api']]+[r['image_equal_domain_macro']['local'] for r in four['recipes'].values()]
    x=np.arange(4);width=.35
    axes[0].bar(x-width/2,[m['auroc'] for m in macro],width,label='AUROC',color='#287f6a')
    axes[0].bar(x+width/2,[m['f1'] for m in macro],width,label='F1 at alpha .05',color='#b86d3a')
    axes[0].set_xticks(x,labels,rotation=25,ha='right',fontsize=8);axes[0].set_ylim(0,1.1)
    axes[0].set_title('Same four normal images; image macro',fontsize=10);axes[0].legend(fontsize=8)
    for i,m in enumerate(macro):
        axes[0].text(i-width/2,m['auroc']+.015,f'{m["auroc"]:.3f}',ha='center',fontsize=7)
        axes[0].text(i+width/2,m['f1']+.015,f'{m["f1"]:.3f}',ha='center',fontsize=7)
    dev={r['name']:r for r in freeze['development_rows']}
    names=list(density['candidates']);dv=[dev[n]['mean_balanced_accuracy'] for n in names]
    hv=[density['candidates'][n]['official']['f1'] for n in names]
    rho=float(spearmanr(dv,hv).statistic)
    axes[1].scatter(dv,hv,s=20,color='#607f9c',alpha=.65)
    chosen=density['primary'];axes[1].scatter([dev[chosen]['mean_balanced_accuracy']],[density['candidates'][chosen]['official']['f1']],marker='*',s=110,color='#b84f3a',label='Development-selected')
    axes[1].axhline(.7288888888888889,linestyle='--',color='#287f6a',linewidth=1,label='Earlier K3 k1')
    axes[1].set_title(f'51 correlated configurations; rank rho={rho:.2f}',fontsize=10)
    axes[1].set_xlabel('Train-synthetic development BA',fontsize=8);axes[1].set_ylabel('Official thyroid F1',fontsize=8)
    axes[1].legend(fontsize=7)
    for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    plot=BASE/'report'/'figures'/'round5_fairness_and_selection.png';fig.savefig(plot,dpi=190);plt.close(fig)
    lines=['# 第五轮：相同参考预算、合成验证偏差与全 conformal','',
      '本轮在原官方测试和第四轮结果已经观察之后开展，全部是后续探索。新增配置先写计划，再用训练来源的验证选择；不按官方测试分数更换主方案。所有新实验不调用付费API，累计保守费用仍为 '+f'{total_spend():.6f} 美元。','',
      '## 目前能交付到什么程度','',
      '拓展一的技术内容已可作为课程成果交付：任务异同、无配对数据的统一正常性框架、可运行图像/表格代码、多个真实模型与API对照、过程记录及报告均已具备。默认固定三折共享近邻结果继续保留为 AUROC=0.9909、AP=0.9269、F1=0.8793；DINO/WRN较高测试分数候选F1=0.8989仍未被开发选择，不升级为独立验证结论。','',
      '课程提交要求还包含仓库链接和单独分工PDF。姓名已按团队提供填写：吴本昭负责图像、张栩涛负责表格与校准、朱胥锦负责对照与报告。分工为建议安排，实际贡献仍由三人确认；学号暂留待补。未自动发布或推送外部仓库。','',
      '## 相同四张正常参考图','',
      '每个查询使用与四图DeepSeek协议完全相同的四个正常图像ID，检索图库同为140张正常图。局部近邻库只含这四张图的全部patch，不含其他图像向量，不用测试或训练异常标签选择配置。输入分辨率、表征及空间处理仍不同。本节只比较图像两个域，不掺入大量表格样本。','']
    for recipe,result in four['recipes'].items():
        m=result['image_equal_domain_macro']['local'];a=result['image_equal_domain_macro']['api']
        lines.append(f'- **{recipe}**：图像宏AUROC/AP/F1={m["auroc"]:.4f}/{m["average_precision"]:.4f}/{m["f1"]:.4f}；对应API为{a["auroc"]:.4f}/{a["average_precision"]:.4f}/{a["f1"]:.4f}。')
    lines+=['',
      'DINO四图的排序很强，但zipper正常测试图误报7/32，hazelnut误报2/40；其F1仍低于API。不能将全正常库主方案的较高整体指标解释为在相同四图条件下全面战胜API。','',
      '## 参考图内部变异归一化','',
      '对每张参考图，留出它并用其余三图计算正常分数；尝试全局中位数比值、最大值比值、IQR标准化，以及参考patch对其余三图的局部半径比值。半径和IQR均有预先固定的下限，不读取查询标签。三个表征乘五个规则共15个组合全保留，没有选测试赢家。','']
    for recipe,rules in variation['recipes'].items():
        lines.append(f'- **{recipe}**：'+ '；'.join(f'{name} 图像F1={r["image_macro"]["f1"]:.4f}' for name,r in rules.items())+'。')
    lines+=['',
      '这些校正没有稳定解决四图条件下的阈值问题，局部半径比值还明显损害排序。四图之间的姿态/纹理差异并不等价于每个查询的正常误差尺度，不能假设除以参考差异一定更合理。','',
      '## 表格九折密度专家搜索','',
      '三套外层分组训练划分使用2026/2027/2028种子，每套保留独立训练来源开发正常与三类合成异常，核心正常再分三折。共51个配置、每配置9次折拟合；不是51个独立算法。包括kNN、局部密度kNN、LOF、GMM、马氏距离、OCSVM、Gaussian KDE，以及带平滑/越界延伸的归纳式直方图和经验CDF变体，另有固定kNN/GMM融合。后两种不是PyOD完整复现，查询批次不更新拟合分布。','',
      '主选择标准是三划分、三合成家族的开发BA均值；平均AUROC与最坏家族AUROC仅为预登记次要选择器。最终九折连续分数取均值，p为两倍九折均值，不挑最好种子。','']
    for selector,name in density['registered_selectors'].items():
        m=density['candidates'][name]['official'];tn,fp,fn,tp=m['confusion_matrix_tn_fp_fn_tp']
        lines.append(f'- **{selector} → {name}**：thyroid AUROC={m["auroc"]:.4f}、AP={m["average_precision"]:.4f}、F1={m["f1"]:.4f}；FP={fp}、FN={fn}、TP={tp}。')
    lines+=['',
      f'主开发目标选中的模型没有改善正式测试。开发BA与测试F1在51个相关配置上的描述性Spearman相关为 {rho:.3f}，不是独立统计试验，也不用于反向选择目标。合成异常可能与真实患病分布不一致，继续扩大搜索不保证收益。',
      f'数值审计发现 {len(issues)} 个非收敛折模型，属于gmm_robust_k10；三个预登记选择器均未选中它，所报选中模型不受该次停止影响。原警告及审计保留，不将未收敛消融当作该算法的充分否定。','',
      '方法来源：[PyOD ECOD作者实现](https://github.com/yzhao062/pyod/blob/master/pyod/models/ecod.py)、[HBOS实现](https://github.com/yzhao062/pyod/blob/master/pyod/models/hbos.py)、[KDE官方文档](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KernelDensity.html)。','',
      '## 共享有监督分类头尝试','',
      '图像允许使用全部50张训练异常，30张正常校准始终留出；其余170正常加50异常做三折分层训练交叉验证，再以选中配置拟合全部220张。冻结表征包括DINO CLS、CLS加patch均值/标准差/最大值、WRN全局加patch统计。共享候选为Logistic、RBF SVM和ExtraTrees的6套配置；表格使用同一分类器配置，正常fit与三类训练生成异常作为训练样本，独立开发来源正常与合成异常作验证，不使用患病测试标签。','',
      f'三域等权开发BA选中 {example["selected"]["view"]} + {example["selected"]["classifier"]}；测试宏AUROC/AP/F1={example["macro"]["auroc"]:.4f}/{example["macro"]["average_precision"]:.4f}/{example["macro"]["f1"]:.4f}。']
    for domain,result in example['domains'].items():
        m=result['official'];lines.append(f'- **{domain}**：AUROC={m["auroc"]:.4f}，F1={m["f1"]:.4f}，混淆矩阵TN/FP/FN/TP={m["confusion_matrix_tn_fp_fn_tp"]}。')
    lines+=['',
      '整体未超过三折正常近邻。这个结果提示不应把“统一框架”强制解释成跨模态使用完全相同分类器和超参数；也不能据一次失败证明任何共享参数方法均不可能有效。真实图像异常与表格合成异常的可获得监督信号不同，必须显式说明。','',
      '## 全 conformal 正常性排名','',
      '新方法不直接把跨折p值平均。对每个查询，将它单独加入正常参考池，重新计算受影响的正常参考分数，再比较查询与所有正常分数的保守排名。图像固定以WRN224全局表征检索四图，参考分数也排除自身；键为图像文件SHA256，避免用数据行次序处理并列。表格为1NN距离；尺度只拟合独立保留开发正常集，参考池为另1562条。查询分别处理，不把整批测试图作为正常参考共同加入。','',
      '增量更新已与逐点暴力重算核对，且测试了重复向量、参考顺序与查询批次不变性。理论依据为[完整conformal原理](https://www.jmlr.org/papers/v9/shafer08a.html)，理论有效性仍要求交换性与评分器对样本排列等变；本题的采样来源并未证明满足这些条件。重复向量本身不自动否定交换性，但若来自关联重复采样，会使独立性假设存疑；之前分组是防泄漏措施，不是有效性证明。','',
      '主表征在计划中固定为WRN448，DINO为消融；alpha=0.05为主，0.01/0.025/0.10仅为敏感性，不按测试F1选阈值。全conformal会更新140张参考图的正常分数，计算与信息利用不同于API单次四图上下文，因此不列为严格相同处理预算。','']
    for recipe,result in full['recipes'].items():
        m=result['macro'];lines.append(f'- **{recipe}**：宏AUROC/AP/F1={m["auroc"]:.4f}/{m["average_precision"]:.4f}/{m["f1"]:.4f}。')
    lines+=['',
      '全conformal主设置没有改善主阈值F1。thyroid在0.05下FP=101、FN=7，相比三折近邻FP=49、FN=12，提高召回但误报增加。理论上更完整的排名程序并不自动最大化F1，参考池、校准尺度、类别稀有度和数据分布仍决定实际取舍。','',
      '## 本轮结论','',
      '默认三折主方案保持不变。新试验增强了关于参考预算、合成验证失配与校准代价的证据，而非通过不断试官方测试寻找新赢家。技术交付可以接受；广义前沿/SOTA结论仍需更强模型和新独立数据。','',
      '![预算匹配与验证偏差](../report/figures/round5_fairness_and_selection.png)','']
    (BASE/'docs'/'round5-results.md').write_text('\n'.join(lines),encoding='utf-8')
    save_json(root/'round5_summary.json',{'same_four_reference':{k:v['image_equal_domain_macro'] for k,v in four['recipes'].items()},
      'density_primary':{'name':density['primary'],'metrics':density['candidates'][density['primary']]['official']},
      'example_classifier':example['macro'],'full_conformal':{k:v['macro'] for k,v in full['recipes'].items()},
      'development_test_f1_rank_correlation_descriptive':rho,'primary_promoted':False,'cost_upper_usd':total_spend(),'all_new_api_calls':0})
    print(BASE/'docs'/'round5-results.md',flush=True)


if __name__=='__main__':main()
