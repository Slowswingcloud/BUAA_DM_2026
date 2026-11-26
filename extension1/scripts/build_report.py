"""Generate an evidence-based progress report and scientific ROC plots."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,roc_auc_score
from common import BASE,save_json


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    results=BASE/'results'
    figure_dir=BASE/'report'/'figures'
    figure_dir.mkdir(parents=True,exist_ok=True)
    primary={}
    for domain in ['hazelnut','zipper']:
        report=read(results/'images_wide_resnet50_2_224_seed2026'/domain/'holdout_results.json')
        primary[domain]=report['selected_labelled_validation']['official']
    primary['thyroid']=read(results/'tabular_round2_seed2026'/'holdout_results.json')['selected']['official']
    macro={key:float(np.mean([m[key] for m in primary.values()])) for key in ['auroc','average_precision','f1','balanced_accuracy']}
    table_runs={r:[read(results/f'tabular_{r}_seed{s}'/'holdout_results.json')['selected']['official'] for s in [2026,2027,2028]]
                for r in ['grouped','round2']}
    table_stability={r:{key:{'mean':float(np.mean([m[key] for m in ms])),'sample_std':float(np.std([m[key] for m in ms],ddof=1))}
                      for key in ['auroc','average_precision','f1']} for r,ms in table_runs.items()}
    avfm=read(results/'anomalyvfm_clip'/'holdout_results.json')
    one=read(results/'one_reference_local'/'holdout_results.json')
    paired_path=results/'frontier_paired_comparison.json'
    paired=read(paired_path) if paired_path.exists() else None
    api=np.load(results/'deepseek_flash'/'holdout_predictions.npz') if paired else None
    save_json(results/'current_summary.json',{'primary':primary,'three_domain_equal_weight_macro':macro,
                  'thyroid_three_split_stability':table_stability,'anomalyvfm_clip':avfm['domains'],
                  'one_reference_local':one['domains']})
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(14,4.6))
    av_scores=np.load(results/'anomalyvfm_clip'/'holdout_scores.npz')
    manifest=read(results/'image_manifest.json')
    for ax,domain in zip(axes[:2],['hazelnut','zipper']):
        wrn_path=results/'images_wide_resnet50_2_224_seed2026'/domain
        wrn=read(wrn_path/'holdout_results.json')
        pred=np.load(wrn_path/'holdout_predictions.npz')
        selected=wrn['selected_labelled_validation']['name']
        one_pred=np.load(results/'one_reference_local'/f'{domain}_predictions.npz')
        sel=np.array([manifest[i]['domain']==domain for i in av_scores['indices']])
        ya=np.array([manifest[i]['label'] for i in av_scores['indices'][sel]])
        curves=[('Local 140-reference',pred['y'],pred[selected],'#1f4e79','-'),
                ('Local same 1-reference',one_pred['y'],one_pred['score'],'#777777','--'),
                ('AnomalyVFM-CLIP 2026',ya,av_scores['score'][sel],'#a0522d','-.')]
        if api is not None:
            curves.append(('DeepSeek Flash API',api[domain+'_y'],api[domain+'_score'],'#111111',':'))
        for label,y,s,color,style in curves:
            fpr,tpr,_=roc_curve(y,s)
            ax.plot(fpr,tpr,label=f'{label} (AUC {roc_auc_score(y,s):.3f})',color=color,linestyle=style,lw=1.7)
        ax.set_title(f'{domain}: official image holdout')
        ax.legend(fontsize=8,loc='lower right')
    pred=np.load(results/'tabular_round2_seed2026'/'holdout_predictions.npz')
    old=np.load(results/'tabular_grouped_seed2026'/'holdout_predictions.npz')
    for label,s,color,style in [('Round 2 frozen selection',pred['selected_score'],'#1f4e79','-'),
                              ('Round 1 frozen selection',old['selected_score'],'#777777','--'),
                              ('Fixed kNN baseline',pred['knn_standard_k10'],'#a0522d','-.')]:
        fpr,tpr,_=roc_curve(pred['y'],s)
        axes[2].plot(fpr,tpr,label=f'{label} (AUC {roc_auc_score(pred["y"],s):.3f})',color=color,linestyle=style,lw=1.7)
    axes[2].set_title('thyroid: official tabular holdout')
    if api is not None:
        fpr,tpr,_=roc_curve(api['thyroid_y'],api['thyroid_score'])
        auc=roc_auc_score(api['thyroid_y'],api['thyroid_score'])
        axes[2].plot(fpr,tpr,label=f'DeepSeek Flash API (AUC {auc:.3f})',color='#111111',linestyle=':',lw=1.7)
    axes[2].legend(fontsize=8,loc='lower right')
    for ax in axes:
        ax.plot([0,1],[0,1],color='#bbbbbb',lw=.8,linestyle=':')
        ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='False positive rate (fraction)',ylabel='True positive rate (fraction)')
    fig.suptitle('Frozen anomaly detectors: per-domain ROC curves',fontsize=14)
    fig.text(.5,.01,'Source: provided course datasets | 2026-11-25 | hazelnut n=55, zipper n=47, thyroid n=1933 | image labels = image-level only',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,.94))
    fig.savefig(figure_dir/'official_holdout_roc.png',dpi=180)
    # Separate print-sized figures keep the labels readable in the course's two-column template.
    short_names={'Local 140-reference':'Local 140','Local same 1-reference':'Local 1',
                 'AnomalyVFM-CLIP 2026':'AnomalyVFM','Round 2 frozen selection':'Round 2',
                 'Round 1 frozen selection':'Round 1','Fixed kNN baseline':'kNN','DeepSeek Flash API':'DeepSeek Flash'}
    for original,domain,n in zip(axes,['hazelnut','zipper','thyroid'],[55,47,1933]):
        small,ax=plt.subplots(figsize=(3.5,2.9))
        for line in original.lines:
            label=line.get_label()
            if label.startswith('_'):
                continue
            title,_,auc=label.partition(' (AUC ')
            ax.plot(line.get_xdata(),line.get_ydata(),color=line.get_color(),linestyle=line.get_linestyle(),
                    label=short_names.get(title,title)+' '+auc.rstrip(')'),lw=1.2)
        ax.plot([0,1],[0,1],color='#bbbbbb',lw=.7,linestyle=':')
        ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='False positive rate (fraction)',ylabel='True positive rate (fraction)')
        ax.set_title(f'{domain}: official holdout ROC (n={n})',fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.xaxis.label.set_size(7.5)
        ax.yaxis.label.set_size(7.5)
        ax.legend(fontsize=7.5,loc='lower right')
        small.text(.5,.015,'Source: course data | 25 Nov 2026',ha='center',fontsize=7.5)
        small.tight_layout(rect=(0,.045,1,1))
        small.savefig(figure_dir/f'{domain}_roc_print.png',dpi=220)
        plt.close(small)
    plt.close(fig)
    lines=['# 拓展一当前实验结果与说明','',
      ('当前已完成统一推理入口、方法调研、两轮验证驱动实验、官方测试、2026 AnomalyVFM-CLIP 对照，以及 DeepSeek Flash 全部 2035 个官方样本的同样本对照。结果支持本地方案在本题任务上达到已测主流模型的相近水平，但不构成全面超越所有前沿模型的证明。' if paired else
       '当前已完成统一推理入口、方法调研、两轮验证驱动实验、官方测试评估及一个 2026 异常专用基础模型对照。DeepSeek 生成式多模态对照正在进行，尚不能据现有结果宣布已达到所有前沿模型的水平。'),'',
      '## 统一方法','',
      '图像与表格没有样本配对。本方案采用模态适配器、正常性专家、独立正常校准三个环节。图像用预训练 WideResNet 局部 patch 与全局表示，表格用训练拟合的尺度变换。邻居距离、局部密度、混合密度与条件残差都是正常性证据；独立校准把异常分数转为正常尾部 p 值。域内参考分布和编码器独立，不声称实现了共享编码器权重或语义迁移。','',
      '图像主方案的配置由训练集 good/bad 开发验证选择，属于使用异常标签的模型选择；表格只用正常训练数据与合成异常选择。另报告固定正常建库图像基线，不能把整个主流程一概称为完全无监督。','',
      '## 冻结主方案的官方测试结果','']
    for domain,m in primary.items():
        lines.append(f'- **{domain}**：AUROC {m["auroc"]:.4f}，AP {m["average_precision"]:.4f}；名义正常尾部阈值 alpha=0.05 时 Precision {m["precision"]:.4f}、Recall {m["recall"]:.4f}、F1 {m["f1"]:.4f}。TN/FP/FN/TP 为 {m["confusion_matrix_tn_fp_fn_tp"]}。')
    lines+=['',f'三个域等权宏平均：AUROC {macro["auroc"]:.4f}，AP {macro["average_precision"]:.4f}，F1 {macro["f1"]:.4f}。这不是混合所有样本后的微平均。','',
      '## 两轮迭代与失败结果','',
      f'- 表格三个内部划分的测试 AUROC：第一轮平均 {table_stability["grouped"]["auroc"]["mean"]:.4f}，样本标准差 {table_stability["grouped"]["auroc"]["sample_std"]:.4f}；第二轮平均 {table_stability["round2"]["auroc"]["mean"]:.4f}，样本标准差 {table_stability["round2"]["auroc"]["sample_std"]:.4f}。两轮均在官方测试打开前完成验证选择并冻结。',
      '- 第二轮扩大 GMM 分量范围，并加入去噪 AE、Deep SVDD。神经方法在三类合成异常验证上没有超过混合密度，不因“深度模型”身份强行采用。',
      '- seed2026 的第二轮 AUROC 和 Recall 改善，但 AP 从约 0.773 降至约 0.722，表明排序整体改善不等于所有指标改善。',
      '- 拉链融合在开发验证上最佳，但测试 AUROC 0.9833 低于固定局部配置的 0.9854；融合的固定阈值 F1 较高。保留预先冻结的选择，不根据测试分数倒换主模型。','',
      '## 2026 模型对照与信息预算','']
    for domain in ['hazelnut','zipper']:
        lines.append(f'- **{domain}**：AnomalyVFM-CLIP 官方 checkpoint AUROC {avfm["domains"][domain]["auroc"]:.4f}；本地 140 参考图主方案 {primary[domain]["auroc"]:.4f}；与 API 使用相同一张正常参考图的本地方法 {one["domains"][domain]["auroc"]:.4f}。')
    lines+=['',
      'AnomalyVFM 为异常专用基础模型，不是生成式 MLLM。其官方全部参数键已严格加载，图像分数使用作者的分类头，输入尺寸 672，FP32 权重配合 BF16 autocast。本地方法使用 140 张域内正常图，前者为零样本模型，因而上面的结果不能当成相同训练信息预算下的普遍算法优越性证明。单参考图消融展示了参考样本数量对效果的明显影响。','',
      '## 可靠性与局限','',
      '- 官方测试每个图像类别只有 15 个异常，AUROC=1.000 不代表总体错误率为零；经验 bootstrap 在完全分离样本上可能退化为 [1,1]，不能据此宣称无不确定性。',
      '- 甲状腺存在重复特征。内部按重复组划分；官方训练/测试重叠涉及 36 种向量、56 条测试记录。去除这些测试记录后，seed2026 第二轮 AUROC 约 0.9721。',
      '- p 值是正常分布的尾部相容性，不是患病概率。有限校准样本、非独立同分布和重复组结构会影响名义 FPR；必须同时报告真实测试误报数。',
      '- 图像没有像素掩码，本工程不报告像素 AUROC、定位 IoU 或掩码准确率。',
      '- 已观察过首轮官方测试；任何后续新设计都必须披露探索性，继续只在训练开发数据上选择，不能把同一测试集的反复使用描述为全新独立验证。','',
      '## 复现与证据','',
      '- 数据审计：`../results/data_audit.json`；预登记：`../results/first_study_registry.json`。',
      '- 每个实验目录保存内部划分、冻结哈希、开发验证结果、官方测试指标及样本级预测。',
      '- 统一原始输入推理已与冻结特征缓存的结果核对，两个图像域及表格均通过。',
      '- 调研、完整协议、过程日志和 API 协议分别见本目录的 `research.md`、`protocol.md`、`lab-notebook.md`、`api-comparison.md`。','',
      '![各域官方测试 ROC](../report/figures/official_holdout_roc.png)','']
    if paired:
        api_lines=['## DeepSeek 完整同样本对照','',
          '提示、正常参考和输出格式在 API 官方测试前冻结。全部 2035 个测试样本都有有效回答；网络失败保留在尝试账本中，经有限显式重试补齐，没有只报告成功子集。', '']
        for domain,data in paired['domains'].items():
            m=data['deepseek_flash']
            api_lines.append(f'- **{domain}**：本地 / DeepSeek 的 AUROC 为 {primary[domain]["auroc"]:.4f} / {m["auroc"]:.4f}，AP 为 {primary[domain]["average_precision"]:.4f} / {m["average_precision"]:.4f}，校准阈值 F1 为 {primary[domain]["f1"]:.4f} / {m["f1"]:.4f}。')
        api_lines+=['',f'三域等权宏平均 AUROC：本地 {paired["equal_domain_macro"]["local"]["auroc"]:.4f}，DeepSeek {paired["equal_domain_macro"]["deepseek_flash"]["auroc"]:.4f}。',
          f'三域等权宏平均 AP：本地 {paired["equal_domain_macro"]["local"]["average_precision"]:.4f}，DeepSeek {paired["equal_domain_macro"]["deepseek_flash"]["average_precision"]:.4f}。',
          f'三域等权宏平均 F1：本地 {paired["equal_domain_macro"]["local"]["f1"]:.4f}，DeepSeek {paired["equal_domain_macro"]["deepseek_flash"]["f1"]:.4f}。','',
          '本地减 API 的配对分层 bootstrap 95% 描述性区间：']
        for metric,difference in paired['macro_difference_local_minus_api'].items():
            lo,hi=difference['ci95']
            api_lines.append(f'- {metric}：点差 {difference["point"]:+.4f}，区间 [{lo:+.4f}, {hi:+.4f}]。')
        api_lines+=['',
          'AUROC 区间跨零，不能声称其优势已被统计证实；AP 的条件区间为正。F1 上本地略低，主要体现拉链上更多误报与更高召回的取舍：本地 FP=4、FN=0；DeepSeek FP=1、FN=1。不能用较高 AUROC 隐去这一差异。','',
          '在相同的一张正常参考图设置下，DeepSeek 的两类图像 AUROC 均高于本地单参考方法。因此，多参考主方案的胜出同时包含域内正常样本利用的优势；现有实验不能把这个收益全部归因于小模型架构更强。','',
          f'全部 API 阶段累计保守费用上界为 {paired["cost_upper_usd"]:.4f} 美元，低于用户授权的 1 美元；这个数字包含未知中断的预算预留及峰时估算，不是账户实际发票。模型使用官方别名 deepseek-flash，调用当日官方文档路由为 V4.1-Flash-1017。','',
          '原始回答、usage、模型别名/指纹、每次尝试费用和失败状态位于 `../results/deepseek_flash/responses.jsonl`；配对指标与区间位于 `../results/frontier_paired_comparison.json`。','']
        insert_at=lines.index('## 可靠性与局限')
        lines[insert_at:insert_at]=api_lines
    follow_path=results/'frontier_paired_comparison_448.json'
    if follow_path.exists():
        follow=read(follow_path)
        fm=follow['equal_domain_macro']['local']
        section=['## 第三轮 448 分辨率候选','',
          '448 特征与评分头在训练开发集上完成选择，随后作为探索性后续评估。首轮本地官方测试已被观察，因此本节不替换预登记研究，也不能把后续区间当成一项全新独立研究。', '']
        for domain in ['hazelnut','zipper']:
            m=follow['domains'][domain]['local']
            normal=read(results/'images_wide_resnet50_2_448_seed2026'/domain/'holdout_results.json')['normal_only']['official']
            section.append(f'- **{domain}**：开发集选择候选 AUROC {m["auroc"]:.4f}、AP {m["average_precision"]:.4f}、F1 {m["f1"]:.4f}；固定正常建库头 AUROC {normal["auroc"]:.4f}、F1 {normal["f1"]:.4f}。')
        section+=['',f'三域宏平均 AUROC/AP/F1 为 {fm["auroc"]:.4f}/{fm["average_precision"]:.4f}/{fm["f1"]:.4f}，均高于本次 DeepSeek 对照的点估计。',
          '该候选的图像评分头也经过开发集选择，不能把全部差异单独归因为分辨率。固定正常建库头的结果提供了另一个受控比较。',
          '候选与 API 的 AUROC 差值区间虽为正，但存在后续探索和训练信息预算差异；F1 差值区间仍跨零。现有证据不足以证明对所有前沿模型的总体优势。','']
        insert_at=lines.index('## 可靠性与局限')
        lines[insert_at:insert_at]=section
    round4=results/'round4_summary.json'
    if round4.exists():
        fourth=read(round4)['primary']
        section=['## 第四轮固定三折共享近邻','',
          f'两种模态共享近邻正常性、交叉拟合和二倍均值 p 合并，三域宏 AUROC/AP/F1 为 {fourth["macro_auroc"]:.4f}/{fourth["macro_average_precision"]:.4f}/{fourth["macro_f1"]:.4f}。',
          '这是原官方测试已观察后的探索；完整更强四参考图 API 对照、折数消融、误报/漏报取舍与最新总费用见 [第四轮结果](round4-results.md)。原预登记研究保留在下文，未被后续高分替换。','']
        latest={'fixed_k3_follow_up':fourth}
        if (results/'crossfit_partition_robustness.json').exists():
            rb=read(results/'crossfit_partition_robustness.json')['macro']
            section+= [f'仅改变三折划分的三个种子，宏F1均值 {rb["f1"]["mean"]:.4f}、样本标准差 {rb["f1"]["sample_std"]:.4f}；没有选择最高分种子。','']
            latest['partition_sensitivity']=rb
        dino=results/'images_dino_crossfit448_seed2026'/'holdout_results.json'
        if dino.exists():
            dr=read(dino);candidate=dr['results']['fusion_wrn0.25']['macro']
            section += [f'DINOv2/WRN融合候选（WRN权重25%）的宏AUROC/F1为 {candidate["auroc"]:.4f}/{candidate["f1"]:.4f}；开发集仍选择原WRN，因此该更高测试分数保留为待独立验证候选，不直接替换默认方案。','']
            latest['backbone_development_selected']=dr['selected']
            latest['explicit_exploratory_fusion_wrn025']=candidate
        summary=read(results/'current_summary.json')
        summary['original_primary_fields_are_initial_frozen_study']=True
        summary['latest_follow_up']=latest
        save_json(results/'current_summary.json',summary)
        lines[2:2]=section
    if (results/'round5_summary.json').exists():
        lines[2:2]=['## 第五轮交付与受控对照','',
          '技术成果已覆盖拓展一要求，默认三折方案不变。新增同四图、密度搜索、共享监督分类头与全conformal没有全面胜出，详见 [第五轮记录](round5-results.md)。同四图DINO的图像宏F1=0.8742，低于API的0.9310，不能把全正常库方案的高分归因为纯架构全面领先。',
          '分工PDF已填写吴本昭、张栩涛、朱胥锦三人姓名；正式提交还需确认实际贡献、按需补充学号并提供代码仓库链接。','']
    (BASE/'docs'/'current-results.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'report':str(BASE/'docs'/'current-results.md'),'figures':str(figure_dir),'macro':macro,'stability':table_stability},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
