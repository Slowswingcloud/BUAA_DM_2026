"""Produce the follow-up record directly from complete, saved experiment results."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import BASE,save_json
from api_budget import total_spend


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    root=BASE/'results'
    primary=read(root/'crossfit_wrn448_k3_seed2026'/'holdout_summary.json')
    original=read(root/'crossfit_frontier_comparison_single.json')
    stronger=read(root/'crossfit_frontier_comparison_retrieved4_webp.json')
    api=read(root/'deepseek_flash_retrieved4_webp'/'comparison_results.json')
    assert api['full_coverage'] and all(r['calibration_complete'] for r in api['domains'].values())
    fig,axes=plt.subplots(1,3,figsize=(10,3.2),layout='constrained')
    plot_series=[('Initial local',read(root/'frontier_paired_comparison.json')['equal_domain_macro']['local']),
                 ('448 follow-up',read(root/'frontier_paired_comparison_448.json')['equal_domain_macro']['local']),
                 ('K3 shared NN',original['equal_domain_macro']['crossfit']),
                 ('Flash 1 ref',original['equal_domain_macro']['api']),
                 ('Flash 4 retrieved',stronger['equal_domain_macro']['api'])]
    colors=['#8596a6','#5894b8','#16764a','#d89245','#a34b42']
    for ax,key,title in zip(axes,['auroc','average_precision','f1'],['Macro AUROC','Macro AP','Macro F1 @ alpha=.05']):
        vals=[m[key] for _,m in plot_series]
        ax.bar(np.arange(len(vals)),vals,color=colors)
        ax.set_xticks(np.arange(len(vals)),[n for n,_ in plot_series],rotation=42,ha='right',fontsize=8)
        ax.set_ylim((.94,1.005) if key=='auroc' else (0,1.05))
        ax.set_title(title,fontsize=10);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        for i,v in enumerate(vals): ax.text(i,v+.002,f'{v:.3f}',ha='center',fontsize=7)
    figure=BASE/'report'/'figures'/'round4_macro.png'
    figure.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(figure,dpi=190);plt.close(fig)
    lines=['# 第四轮：共享近邻、交叉拟合与更强 API 参考', '',
       '本轮保留三折 K=3 为预先固定主设置，二折、五折与 GMM 为消融。它发生在原官方测试已观察之后，属于后续探索；所有区间仅描述当前样本、固定模型和校准条件下的差异，不校正多轮探索，不等于新独立验证。', '',
       '## 方法与统一性', '',
       '图像采用固定 ImageNet WRN50-2、448 输入、局部投影和 2048 向量 k-center 记忆库，聚合最高 1% patch 的最近邻距离；表格采用标准化六维向量的 k=1 最近邻距离。两种模态共享正常参考近邻原则、交叉拟合、尾部校准与决策规则，允许各自的表征和正常库。主配置未用图像训练异常标签选择检测头，也未用表格测试异常训练。', '',
       '每个图像域原拟合加校准共 170 张正常图进入核心集，原 30 张开发正常图留在所有折之外。三折每折拟合 113/114 张、校准 57/56 张。表格核心 1562 条，重复数值记录分组进入同一折，277 条原开发正常记录留出；其开发异常仅为训练来源的三类合成数据。', '',
       '各折输出正常尾部 p 值，最终 p=min(1,2×mean(p_fold))；alpha=0.05 为主，0.10 为敏感性分析。直接平均 p 仅作为无一般有效性保证的消融保存。二倍均值合并允许折间依赖，但要求每个分量 p 值本身有效；正常样本交换性与甲状腺重复采样结构使本数据上的无条件误报保证不能直接宣称成立。连续排序分数使用各折校准中位数/IQR 归一化后的 asinh 分数均值，与决策 p 值分开。', '',
       '依据：[Vovk & Wang](https://arxiv.org/abs/1212.4966)；近期交叉 conformal 异常检测研究见 [Garg & Majumder 2025](https://proceedings.mlr.press/v266/garg25a.html)。本实现采用自己的固定折方案，并非后者 B_aKC+ 的完整复现。', '',
       '## 固定三折主方案', '']
    for domain in ['hazelnut','zipper','thyroid_knn']:
        m=primary[domain]['safe_2mean_alpha005'];tn,fp,fn,tp=m['confusion_matrix_tn_fp_fn_tp']
        lines.append(f'- **{domain}**：AUROC={m["auroc"]:.4f}，AP={m["average_precision"]:.4f}，F1={m["f1"]:.4f}；TP={tp}、FP={fp}、FN={fn}、TN={tn}。')
    macro=primary['shared_nearest_neighbor']
    lines+=['',f'三域等权宏 AUROC/AP/F1/BA={macro["macro_auroc"]:.4f}/{macro["macro_average_precision"]:.4f}/{macro["macro_f1"]:.4f}/{macro["macro_balanced_accuracy"]:.4f}。', '',
      '原固定单划分 k1 表格基线 AUROC=0.9711、F1=0.6192、FP=100、FN=7；新三折 k1 为 FP=49、FN=12。相对最初 GMM 选择主方案 FP=130、FN=5，新方案明显减少误报，同时牺牲部分召回。该变化也包含拟合/校准样本数量和多模型集成的变化，不能全部归因于一个校准公式。', '',
      '## 折数与专家消融', '']
    ablations={}
    for k in [2,3,5]:
        folder=root/f'crossfit_wrn448_k{k}_seed2026'
        r=read(folder/'holdout_summary.json');d=read(folder/'development_summary.json')
        shared=r['shared_nearest_neighbor'];expert=r['gmm_expert_ablation']
        ablations[str(k)]={'shared':shared,'gmm':expert,'image_min_p':d['hazelnut']['minimum_possible_merged_p']}
        lines.append(f'- **K={k}**：共享近邻宏 AUROC={shared["macro_auroc"]:.4f}、AP={shared["macro_average_precision"]:.4f}、F1={shared["macro_f1"]:.4f}；GMM 专家宏 F1={expert["macro_f1"]:.4f}；图像最小可达合并 p={d["hazelnut"]["minimum_possible_merged_p"]:.5f}。')
    lines+=['',
       '五折时每折仅 34 张校准图，2/(34+1)=0.05714>0.05；任何候选都无法被主阈值判为异常，因此图像 F1=0，尽管连续 AUROC 接近 1。这是有限校准分辨率造成的确定性限制，保留失败结果，不靠测试结果更换阈值挽救。', '',
       '## 四参考图 API 对照', '',
       '检索器使用固定 WRN224 全局特征的余弦相似度，从原本地 140 张正常拟合图图库中为每张查询确定四张正常参考，不读取查询标签，不把查询放入图库。开发/校准/官方测试分别 40/60/102 个图像请求。表格提示、32 条参考及模型设置不变，复用原 2225 条有效表格回答，新费用为零，不重复记账。', '',
       '本轮图像使用原尺寸无损 WebP；每次编码均断言解码 RGB 像素与原图完全一致，不裁剪、不缩放。原 PNG 试调用的两次连接失败及后续所有失败仍计费留档。无损编码后曾成功，但不能据此断言原故障必然由上传体积引起。', '',
       '思路参考 [MoXpert 作者实现](https://github.com/Ed1sonChen/MoXpert) 的正常参考检索；不声称复现其知识与推理专家。另已调研 [AD-Copilot 作者实现](https://github.com/jam-cc/AD-Copilot)，尚未运行，不能列为已战胜基线。', '']
    for label,comparison in [('原单参考 API',original),('四图检索 API',stronger)]:
        m=comparison['equal_domain_macro']['api']
        lines+=['',f'**{label}** 宏 AUROC/AP/F1={m["auroc"]:.4f}/{m["average_precision"]:.4f}/{m["f1"]:.4f}。三折共享近邻减 API 的描述性配对 95% 区间：']
        for metric,difference in comparison['macro_difference'].items():
            lo,hi=difference['ci95']
            lines.append(f'- {metric}：差值 {difference["point"]:+.4f}，区间 [{lo:+.4f}, {hi:+.4f}]。')
    lines+=['',
       '四图检索提高了 API 可用的正常样本覆盖，但不是完全相同信息预算：VLM 每次只见四图，本地主方案每折见 113/114 张，核心正常图合计170张；检索图库140张，检索与检测图像尺度也不同。表格本地正常库1562条，API上下文只有32条参考。本轮支持本题任务检测性能的比较，不能隔离出纯架构优势。', '',
       f'全部 API 协议共享的保守费用合计 **{total_spend():.6f} 美元**，低于已授权 1 美元；该数字包含失败/未知请求预留和峰时计价，不是账户发票。四参考无损图协议单独新增记账 {api["conservative_cost_usd"]:.6f} 美元；重复利用的表格预测没有新生成费用。', '',
       '## 结论与复现', '',
       '固定三折共享近邻是可运行的统一方法候选，降低表格误报并改善当前基准的宏 F1。是否超过本轮更强 API，以保存的配对指标为准；正区间仍不抵消后续探索、小测试规模、未知预训练来源和正常参考预算差异。当前不能据此证明对所有最新前沿模型或新分布都成立。', '',
       '原始图像/表格统一入口为 `UnifiedCrossfitDetector.predict`，两类图像与表格开发样本的原始输入推理核对通过。完整重现命令见 README；模型、冻结计划、样本级分数、各折 p 值、消融和费用账本均保留。', '',
       '![宏指标比较](../report/figures/round4_macro.png)', '']
    robustness=root/'crossfit_partition_robustness.json'
    merger=root/'crossfit_pmerge_development_selected'/'holdout_results.json'
    if robustness.exists() and merger.exists():
        rb=read(robustness);mg=read(merger)
        extra=['## 后续稳定性与合并规则尝试','',
          '划分种子2026/2027/2028全部报告，不选择最高分种子。这里固定核心集、开发集和每折模型随机种子，仅改变核心集的三折划分；不能把它解释为所有训练随机性或新数据集的泛化检验。','']
        for metric,value in rb['macro'].items():
            extra.append(f'- 宏 {metric}：三个值 '+', '.join(f'{v:.4f}' for v in value['values'])+f'；均值 {value["mean"]:.4f}，样本标准差 {value["sample_std"]:.4f}。')
        extra+=['',
          '另在保留训练开发集上，以两图像域和三类表格合成家族的等域平衡准确率选择一个共享合并规则。候选固定为二倍均值、1.5倍三折中位数、最大p、Bonferroni三倍最小p；并列按登记顺序。所有规则在各分量p有效时允许任意依赖；开发选择本身与折模型相关，因此最终选中规则仍不宣称无条件校准保证。','',
          f'开发集选择 **{mg["selected_rule"]}**。其测试宏F1为 {mg["results"][mg["selected_rule"]]["macro"]["f1"]:.4f}，原固定二倍均值为 {mg["results"]["mean2"]["macro"]["f1"]:.4f}；宏BA由 {mg["results"]["mean2"]["macro"]["balanced_accuracy"]:.4f} 变为 {mg["results"][mg["selected_rule"]]["macro"]["balanced_accuracy"]:.4f}。',
          '甲状腺中位数方案FP=65、FN=9，相对原FP=49、FN=12提高召回，但增加误报，F1下降。它是不同误报/漏报代价的备选，不因开发目标提高就称为全面改善。原固定三折二倍均值结果继续作为独立命名方案保留。','']
        lines[-2:-2]=extra
    dino_path=root/'images_dino_crossfit448_seed2026'/'holdout_results.json'
    if dino_path.exists():
        dr=read(dino_path)
        extra=['## DINOv2 特征与融合尝试','',
          '新增固定公开 DINOv2-small（Meta facebook/dinov2-small），下载前固定版本，权重核验上游LFS SHA256；不执行远程模型代码。448整图、最终LayerNorm patch token单位化，不裁剪。沿用原三折、2048 k-center正常库、最高1%距离聚合和二倍均值p决策。',
          '比较原WRN、DINO单独、WRN权重0.25/0.5/0.75三种融合。融合归一化只拟合保留开发正常图，校准图独立。两图像域共享一种候选方案，按训练开发平衡准确率选择；这一步使用训练图像异常标签，不称为完全无监督。表格仍为原三折k1。','',
          f'开发集冻结选择 **{dr["selected"]}**；以下所有测试消融均保留，不按测试最高分重选。','']
        for name,result in dr['results'].items():
            m=result['macro']
            extra.append(f'- **{name}**：宏AUROC/AP/F1={m["auroc"]:.4f}/{m["average_precision"]:.4f}/{m["f1"]:.4f}；榛果F1={result["hazelnut"]["f1"]:.4f}，拉链F1={result["zipper"]["f1"]:.4f}。')
        extra+=['','该轮也改变了表征、patch分辨率和向量单位化，不是仅替换模型名称的受控实验。DINOv2是视觉基础表征，不是生成式MLLM，也不能代替最新旗舰模型对照。','']
        lines[-2:-2]=extra
    (BASE/'docs'/'round4-results.md').write_text('\n'.join(lines),encoding='utf-8')
    save_json(root/'round4_summary.json',{'primary':macro,'ablations':ablations,'comparisons':{'single':original['macro_difference'],'retrieved4':stronger['macro_difference']},
              'cost_upper_usd':total_spend(),'status':'exploratory; fixed K3; no claim of universal frontier superiority'})
    print(BASE/'docs'/'round4-results.md',flush=True)


if __name__=='__main__':
    main()
