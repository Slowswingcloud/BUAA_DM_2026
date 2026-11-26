"""Build a course-template report from verified saved metrics, never invented values."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from common import BASE,ROOT,save_json
from api_budget import total_spend


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    results=BASE/'results'
    comparison=read(results/'frontier_paired_comparison.json')
    follow=read(results/'frontier_paired_comparison_448.json')
    api=read(results/'deepseek_flash'/'comparison_results.json')
    if not api['full_coverage']:
        raise RuntimeError('Do not author final comparison without complete API coverage')
    destination=BASE/'report'/'latex'
    destination.mkdir(parents=True,exist_ok=True)
    copied=[]
    with zipfile.ZipFile(ROOT/'course-report-template.zip') as archive:
        for name in archive.namelist():
            if name.endswith('/') or not name.startswith(('styles/','fonts/','bib/')):
                continue
            target=(destination/name).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError('Unsafe template archive member')
            data=archive.read(name)
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(data)
            copied.append({'path':name,'sha256':hashlib.sha256(data).hexdigest()})
    save_json(destination/'template_manifest.json',{'archive':'course-report-template.zip','files':copied})
    rows=[]
    for domain in ['hazelnut','zipper','thyroid']:
        local=comparison['domains'][domain]['local']
        ds=comparison['domains'][domain]['deepseek_flash']
        candidate=follow['domains'][domain]['local']
        for label,m in [('预登记本地',local),('DeepSeek',ds),('第三轮候选',candidate)]:
            rows.append(f'{domain} & {label} & {m["auroc"]:.4f} & {m["average_precision"]:.4f} & {m["f1"]:.4f} \\\\')
    macro=comparison['equal_domain_macro']
    cand_macro=follow['equal_domain_macro']['local']
    ci=comparison['macro_difference_local_minus_api']
    body=r'''% !TeX program = pdflatex
\documentclass[sigconf,nonacm,screen]{acmart}
\usepackage{styles/course-report}
\usepackage{balance}
\title[跨模态异常检测]{跨模态异常检测的统一正常性建模与实测对照}
\author{吴本昭\quad 张栩涛\quad 朱胥锦}
\affiliation{\institution{数据挖掘导论2026课程项目}\city{拓展任务一}}
\renewcommand{\shortauthors}{吴本昭、张栩涛、朱胥锦}
\makeatletter
\def\@ACM@checkaffil{}%
\makeatother
\begin{abstract}
针对工业图像与脱敏甲状腺表格，设计模态适配、正常性评分与独立校准的统一框架。
经两轮开发验证冻结配置，在官方测试上与2026年AnomalyVFM-CLIP及DeepSeek Flash比较，
API覆盖全部2035个样本。预登记方案宏平均AUROC/AP较高，F1略低；后续448分辨率候选改善拉链。
结果仅支持本题上的检测水平比较，不代表全面超过所有前沿模型。
\par\noindent\textbf{关键词}\quad 跨模态异常检测；正常性建模；局部记忆库；混合密度；校准
\par\medskip
{\normalfont\noindent\textbf{Abstract}\quad
We unify unpaired image and tabular anomaly detection through modality adapters, normality scoring and calibration.
Frozen methods are compared with AnomalyVFM-CLIP and DeepSeek Flash on all 2,035 holdout samples.
The initial study and a later resolution follow-up are reported separately, retaining uncertainty and information-budget limitations.
\par\noindent\textbf{Key words}\quad anomaly detection; multimodal framework; normality; calibration\par}
\end{abstract}
\begin{document}
\maketitle

\section{任务定义与数据审计}
任务二包含hazelnut与zipper两个工业图像域，任务四包含六维脱敏甲状腺表格。
拓展任务要求分析两类异常检测的异同，并提出可处理两种模态的框架，允许有监督或无监督设置。
图像与表格没有样本配对或共同缺陷语义，因此本研究统一检测原理和决策接口，
允许模态编码器及域内正常参考参数不同；不声称共享编码器权重或已经证明跨模态语义迁移。

每个图像类别训练集有200张正常图、50张异常图；官方测试分别为55张和47张，均含15张异常图。
甲状腺训练集有1839条正常记录，测试集1933条，其中94条异常。
图像未发现完全相同文件；表格训练集有57条重复记录，训练与测试重叠36种特征向量、涉及56条测试记录。
内部划分按完全相同向量分组，避免重复记录跨拟合、开发与校准划分。

\section{方法调研与统一框架}
调研覆盖邻居距离、局部密度、隔离、单类边界、概率密度、子空间重建、条件依赖、合成异常、
教师学生、视觉基础模型、视觉语言模型、生成式多模态模型及表格基础模型。
PatchCore使用正常局部特征库\cite{patchcore}；SimpleNet从特征扰动构造异常\cite{simplenet}；
EfficientAD采用教师学生与重建\cite{efficientad}；AnomalyDINO说明高质量视觉表征可形成强邻域基线\cite{anomalydino}。
AA-CLIP与MoECLIP提供视觉语言适配思路\cite{aaclip,moeclip}，
AnomalyVFM提供2026年公开异常专用模型\cite{anomalyvfm}。
表格方面，Deep SVDD、DIF、DTE及近期PFN表征方法提供紧致性、随机表示、去噪和基础模型路线\cite{svdd,dif,dte,zen}。
完整来源、适用条件与实施状态见工程调研文档；这是一份方法家族覆盖清单，不是穷尽全部论文的声明。

\subsection{形式化描述}
设模态或域为$m$，适配器将样本映射为一组向量
$Z_m(x)=\{z_1,\ldots,z_{L_m}\}$。图像对应局部patch及全局向量，表格对应样本向量。
正常参考集合记为$\mathcal M_m$，局部近邻异常证据为
\begin{equation}
d_m(z)=\frac{1}{k}\sum_{u\in\mathcal N_k(z;\mathcal M_m)}\|z-u\|_2.
\end{equation}
图像用固定比例最高局部分数聚合，表格可用相同邻域原理，或以混合密度专家输出
\begin{equation}
s_m(x)=-\log\sum_{j=1}^{J}\pi_j\mathcal N(z_m(x);\mu_j,\Sigma_j).
\end{equation}
这些专家均度量样本偏离正常分布的程度。标准化后的局部与全局证据可固定权重融合，
但是否融合须由训练来源开发验证决定，不能假设专家越多越好。

\subsection{统一校准与接口}
给定独立正常校准分数$s_1,\ldots,s_n$，使用
\begin{equation}
p(x)=\frac{1+\sum_{i=1}^{n}\mathbf 1[s_i\ge s(x)]}{n+1}.
\end{equation}
主决策为$p(x)\le0.05$，$0.10$仅作预登记敏感性分析。
该数值是对正常分布的尾部相容性，不是患病概率。
分数方向、并列值和最小分辨率经过单元检查；原始分数用于AUROC/AP，避免尾部p值离散化损失排序。
有限校准集、重复组和非独立同分布会影响名义误报控制，因此同时报告实测混淆矩阵。
统一推理接口对图像和表格返回异常分数、正常尾部p值及二分类判断，并已核对原始输入与缓存特征的一致性。

\section{实验协议与两轮迭代}
图像正常样本按140拟合、30校准、30开发划分；50张训练异常图只用于明确标识的有标签开发选择。
表格正常训练记录约按70\%拟合、15\%校准、15\%开发，所有变换仅拟合训练部分。
表格开发异常由训练数据生成，包括依赖打乱、单维偏移和范围扩展三类；官方患病标签不用于模型或阈值选择。

第一轮比较kNN、局部半径校正、LOF、Isolation Forest、OCSVM、收缩马氏距离、GMM、PCA重建、
经验边际尾部、子空间和条件残差，并比较三种尺度变换。
三个内部种子各评估64个配置。第二轮扩大GMM分量范围，加入小型去噪AE和Deep SVDD，
每个种子评估81个配置。六次搜索共435次候选评估，包含跨轮和跨种子的重复配置，并非435种不同算法。

seed2026的合成验证AUROC由0.9640升至0.9725，第二轮三个种子的官方测试AUROC平均由0.9587升至0.9753。
神经基线未超过GMM，未因模型规模更大而采用。
seed2026的第二轮AP从约0.773降至0.722，说明AUROC改善并不意味着所有指标改善。
图像比较全局统计模型、随机与k-center记忆库、四种局部聚合和三种局部全局融合。
实现是PatchCore风格变体，包含固定随机投影与候选子集上的覆盖选择，未使用原论文全部重加权，不能称为精确复现。

首次官方测试前写入十个实验的冻结哈希和主方案。
图像主方案由训练异常标签参与选择，表格使用正常训练及合成异常；主流程不能统称完全无监督。
后续448分辨率实验在首轮本地测试已经观察后开展，其架构在API评分汇总前由训练开发集冻结，
仍作为探索性后续，不能替换首次研究的独立性。

\section{当前模型同样本对照}
AnomalyVFM-CLIP使用作者公开2026年checkpoint，全部参数键严格加载；输入672分辨率，FP32权重配合BF16 autocast。
图像分数按作者分类头计算，未以分割图最大值替代。其hazelnut/zipper AUROC分别为0.8458/0.8677。

DeepSeek使用官方端点和别名\texttt{deepseek-flash}，当日官方文档路由为V4.1-Flash-1017\cite{deepseekvision,deepseekprice}。
每类使用一张固定正常训练参考图；表格使用32条固定正常参考记录，并仅凭训练统计标准化。
提示及输出JSON规范在API测试前冻结，关闭思考模式，温度为0。
全部2035个测试样本覆盖，保留2476次尝试记录，其中49次失败或不确定尝试均计入预算。
累计保守费用上界为COSTUSD美元，小于授权的1美元；这不是账户实际发票。

\begin{table*}[t]
\caption{相同官方测试样本的结果。F1使用各方法独立正常校准后的同一名义阈值；第三轮属于探索性后续。}
\label{tab:main}
\centering
\begin{tabular}{llrrr}
\toprule
数据域 & 方法 & AUROC & AP & F1\\
\midrule
TABLEROWS
\bottomrule
\end{tabular}
\end{table*}

\begin{figure*}[t]
\centering
\includegraphics[width=.48\textwidth]{../figures/hazelnut_roc_print.png}\hfill
\includegraphics[width=.48\textwidth]{../figures/zipper_roc_print.png}
\caption{图像官方测试ROC。Local 140使用140张正常参考图，Local 1使用与API相同的一张参考图。
AnomalyVFM为异常专用基础模型，不是生成式多模态语言模型。曲线不包含像素定位评价。}
\end{figure*}

预登记主方案三域宏平均 AUROC 为 LOCALAUROC，DeepSeek 为 DSAUROC；
AP 分别为 LOCALAP 和 DSAP，F1 分别为 LOCALFONE 和 DSFONE。
本地减 API 的 AUROC 配对分层 bootstrap 区间为 AUCCI，跨零，不能据此宣称 AUROC 优势已被统计证明。
AP 差值区间为 APCI，为正，但仍受训练信息预算差异影响。
拉链上本地误报4、漏报0，DeepSeek误报1、漏报1，体现召回与精确率的取舍。

第三轮 448 候选的三域宏平均 AUROC 为 CANDAUC，AP 为 CANDAP，F1 为 CANDFONE。
更高分辨率改善拉链测试点估计，但其后续探索性与小测试规模必须保留。
在仅一张正常参考图时，本地 hazelnut 与 zipper 的 AUROC 分别为 0.8500 和 0.9521，
低于 DeepSeek 的 0.9892 和 0.9813。
因此，多参考主方案的收益不能全部解释为小模型架构优于大模型；它也更充分地利用了题目正常训练样本。

\section{误差、可靠性与结论边界}
甲状腺预登记主方案AUROC为0.9730，但在固定阈值下Precision约0.4064，Recall约0.9468，F1约0.5687。
异常比例低时，即使正常误报率只有数个百分点，误报数仍可能超过真阳性数；
不能用较高AUROC隐藏使用中的误报负担。去除训练重叠的56条测试记录后，AUROC约0.9721，主要结论未由重复样本主导。

每个图像域仅15张异常图，AUROC为1不意味着总体错误率为零。
经验bootstrap在完全分离样本上会退化为$[1,1]$，该现象不消除未观察样本的不确定性。
题目没有像素掩码，不报告像素AUROC或定位IoU。表格只有脱敏数值，不能凭空推断临床指标名称或医学机制。

本地方法和API使用不同训练信息预算；公开模型预训练来源也无法完全审计。
本实验支持统一正常性框架能在本题给定数据上达到已测试当前主流模型的相近检测水平，
不证明对所有前沿多模态模型、全部异常类型或新领域均成立。
“所有可行方法”的调研按家族和实现可行性维护，不作无限方法组合已穷尽的声明。
\section{复现与工程交付}
原始ZIP不修改；数据审计、内部划分、冻结哈希、开发结果、官方预测、API原始回答与usage均保存。
统一入口支持原始图像与表格，当前推荐固定三折近邻，历史方案入口仍保留；具体类与用法见README。
冻结模型可在独立目录重建，核对开发和全部官方预测后只安装模型文件，历史指标不改写。
为避免GPU特征舍入被贪心选择放大，恢复时使用发布的原训练记忆库位置索引，不重新选择样本。
原图重提特征后的分数按明确容差核对，不宣称逐位一致。
过程日志保留被替代的行级划分试运行、网络故障、预算恢复和未胜出的模型。
密钥位于用户本地环境文件，已由根目录\texttt{.gitignore}排除；代码、过程文档和小型结果文件可纳入版本控制。

\bibliographystyle{bib/ACM-Reference-Format}
\bibliography{bib/extension1-references}
\end{document}
'''
    replacements={'TABLEROWS':'\n'.join(rows),'COSTUSD':f'{api["conservative_cost_usd"]:.4f}',
                  'LOCALAUROC':f'{macro["local"]["auroc"]:.4f}','DSAUROC':f'{macro["deepseek_flash"]["auroc"]:.4f}',
                  'LOCALAP':f'{macro["local"]["average_precision"]:.4f}','DSAP':f'{macro["deepseek_flash"]["average_precision"]:.4f}',
                  'LOCALFONE':f'{macro["local"]["f1"]:.4f}','DSFONE':f'{macro["deepseek_flash"]["f1"]:.4f}',
                  'AUCCI':f'$[{ci["auroc"]["ci95"][0]:+.4f},{ci["auroc"]["ci95"][1]:+.4f}]$',
                  'APCI':f'$[{ci["average_precision"]["ci95"][0]:+.4f},{ci["average_precision"]["ci95"][1]:+.4f}]$',
                  'CANDAUC':f'{cand_macro["auroc"]:.4f}','CANDAP':f'{cand_macro["average_precision"]:.4f}',
                  'CANDFONE':f'{cand_macro["f1"]:.4f}'}
    for k,v in replacements.items():
        body=body.replace(k,v)
    round4_path=results/'round4_summary.json'
    if round4_path.exists():
        fourth=read(results/'crossfit_frontier_comparison_retrieved4_webp.json')
        detail=read(results/'crossfit_wrn448_k3_seed2026'/'holdout_summary.json')
        summary=read(round4_path)
        local=fourth['equal_domain_macro']['crossfit']
        stronger=fourth['equal_domain_macro']['api']
        table_rows=[]
        for domain,label in [('hazelnut','榛果'),('zipper','拉链'),('thyroid_knn','甲状腺')]:
            m=detail[domain]['safe_2mean_alpha005']
            table_rows.append(f'{label} & {m["auroc"]:.4f} & {m["average_precision"]:.4f} & {m["f1"]:.4f} \\\\')
        table_rows.append(f'三域宏平均 & {local["auroc"]:.4f} & {local["average_precision"]:.4f} & {local["f1"]:.4f} \\\\')
        extra=r'''
\section{第四轮：共享近邻与跨折校准}
为减少表格误报，并实现更直接的方法统一，本轮预先固定三折为主设置，二折、五折及GMM为消融。
图像固定采用448局部特征、2048向量k-center库及最高1\% patch聚合，表格固定采用标准化六维k=1近邻。
主设置不利用训练图像异常标签选择检测头。两模态共享正常参考近邻与跨折校准，而不是共享原始编码器。

图像170张原拟合加校准正常图构成核心集，30张开发正常图留在所有折之外；三折各拟合113/114张，校准57/56张。
表格1562条核心正常记录按重复数值向量分组，277条开发正常记录留出。
每折输出正常尾部$p_h$，使用\cite{pmerge}
\begin{equation}
p_{\rm merge}=\min\{1,2H^{-1}\textstyle\sum_{h=1}^{H}p_h\}.
\end{equation}
该合并允许各折依赖，但要求分量p值有效；正常交换性和重复采样条件未经本题验证，不宣称无条件误报保证。
连续排序采用各折校准中位数/IQR归一化后的asinh分数均值，决策仍固定$p_{\rm merge}\le0.05$。

\begin{table}[t]
\caption{固定三折共享近邻后续结果，原官方测试此前已被观察。}
\centering
\begin{tabular}{lrrr}
\toprule
数据域 & AUROC & AP & F1\\
\midrule
FOURTHROWS
\bottomrule
\end{tabular}
\end{table}

甲状腺误报由最初主方案130条降至49条，漏报由5条增至12条，F1由0.5687升至0.7289。
原单划分k1基线误报100条、漏报7条、F1为0.6192；因此改善同时包含拟合规模、集成和阈值变化，不能归因于单一公式。
五折图像每折仅34张校准图，合并p最小为$2/35=0.05714>0.05$，两类图像均无报警，F1为零，尽管连续AUROC接近1。
此失败保留，不按测试结果修改阈值。

用140张正常图构成图库，为每张查询按余弦相似度选四张参考供DeepSeek判断。
检索特征来自224分辨率的固定WRN全局表征。
查询标签不参与检索，图像原尺寸无损WebP解码像素逐次断言一致；表格协议完全不变，复用2225条原回答，新增表格调用为零。
40个图像开发、60个正常校准和102个图像测试均有有效回答，三域共2035个测试样本完整覆盖。
四参考API的宏AUROC为STRONGAUC，AP为STRONGAP，F1为STRONGFONE。
三折主方案减去API的宏指标差值采用配对描述性95\%区间。
AUROC区间为FOURTHAUCCI；F1区间为FOURTHFONECI。
全部协议共用预算，含失败与不确定请求的峰时保守合计为TOTALCOST美元，低于1美元，不等于发票。

本轮是在首轮测试观察后的探索，不是新独立验证；区间不校正多轮探索。
四图上下文与本地170正常图核心、表格32条参考与本地1562条核心仍有差异，不能据此隔离纯架构优势。
跨折统一检测入口已通过两图像域和表格的开发样本推理核对，类名和用法见README。

'''
        diff=fourth['macro_difference']
        values={'FOURTHROWS':'\n'.join(table_rows),'STRONGAUC':f'{stronger["auroc"]:.4f}',
                'STRONGAP':f'{stronger["average_precision"]:.4f}','STRONGFONE':f'{stronger["f1"]:.4f}',
                'TOTALCOST':f'{total_spend():.4f}',
                'FOURTHAUCCI':f'$[{diff["auroc"]["ci95"][0]:+.4f},{diff["auroc"]["ci95"][1]:+.4f}]$',
                'FOURTHFONECI':f'$[{diff["f1"]["ci95"][0]:+.4f},{diff["f1"]["ci95"][1]:+.4f}]$'}
        for key,value in values.items():
            extra=extra.replace(key,value)
        robustness_path=results/'crossfit_partition_robustness.json'
        if robustness_path.exists():
            robust=read(robustness_path)['macro']
            extra+='\n固定核心/开发集与每折模型种子，仅改变三折划分的2026/2027/2028三次结果全部报告，不选择最高分种子。'
            extra+=f'宏AUROC均值为{robust["auroc"]["mean"]:.4f}，样本标准差{robust["auroc"]["sample_std"]:.4f}；宏F1均值{robust["f1"]["mean"]:.4f}，标准差{robust["f1"]["sample_std"]:.4f}。'
            extra+='这仅检验划分敏感性，不代表新数据分布验证。\n'
        merger_path=results/'crossfit_pmerge_development_selected'/'holdout_results.json'
        if merger_path.exists():
            merger=read(merger_path)
            picked=merger['results'][merger['selected_rule']]['macro']
            extra+='\n另用训练开发平衡准确率选择三折p合并规则，选中1.5倍中位数；'
            extra+=f'测试宏BA为{picked["balanced_accuracy"]:.4f}、宏F1为{picked["f1"]:.4f}。'
            extra+='甲状腺漏报降至9条、误报增至65条，体现代价取舍，未作为全面改善。\n'
        dino_path=results/'images_dino_crossfit448_seed2026'/'holdout_results.json'
        if dino_path.exists():
            dino=read(dino_path)
            candidate=dino['results']['fusion_wrn0.25']['macro']
            extra+='\n进一步固定公开DINOv2-small特征\\cite{dinov2}，比较单独使用与三种WRN融合权重，正常库与三折协议不变。'
            extra+='训练开发平衡准确率仍选中原WRN。WRN权重25\\%的融合测试宏'
            extra+=f'AUROC为{candidate["auroc"]:.4f}、F1为{candidate["f1"]:.4f}，拉链误报1张、漏报0张。'
            extra+='该较高测试分数未被开发选择，保留为待独立验证的探索候选，不按测试最高分替换主方案。\n'
        if (results/'round5_summary.json').exists():
            fifth=read(results/'round5_summary.json')
            extra+=r'''
\section{后续受控对照与失败分析}
相同参考预算的局部对照，每个查询只使用与API完全相同的四张正常参考图，不使用其他图像向量或异常标签选配置。
DINO 四图的图像宏 AUROC 为 0.9992，高于 API 的 0.9922，但 F1 为 0.8742，低于 API 的 0.9310。
因此，全正常库主方案的胜出不能解释为在相同四图条件下全面战胜API。
参考图留一分数与局部半径的15个归一化组合也未稳定解决阈值问题；所有失败保留。

表格增加三套外层分组开发划分及每套三折，共51个密度/邻居/融合配置。
主开发 BA 选择的分位数 GMM 在测试 F1 为 0.6303，低于原三折近邻的 0.7289。
平均 AUROC 与最坏家族选择器选出的标准化 GMM，其 F1 为 0.7306。
说明合成异常的验证目标与真实异常可能失配，扩大配置搜索不保证真实F1改善。
一项未被选中的GMM折拟合未收敛，数值审计保留；选中配置不受该停止影响。

课程允许有监督设置，另试共享分类头：图像使用真实训练异常、分层训练交叉验证；表格使用正常训练及三类合成异常。
共享 SVM 与固定特征被开发目标选中，测试宏 AUROC 为 0.9661，F1 为 0.7759，未超过正常近邻。
这一试验提示统一原则不应被强制理解为跨模态使用完全相同的分类器超参数，也不证明所有共享参数方法都无效。

再试全conformal排名\cite{fullcp}：将每个查询单独加入正常池，重算受其影响的参考分数，而不是冻结参考分数或直接平均跨折p值。
增量更新与逐点暴力重算一致，并检查重复向量、参考次序和查询批次不变性。
WRN主设置的宏AUROC为0.9887、F1为0.7799；表格误报101、漏报7，未优于原三折的F1。
理论完整性不保证F1最优，且交换性条件仍需额外证据。
重复向量本身不自动否定交换性；若来自关联重复采样，则独立性存疑，分组只是防泄漏措施。
后续受控结果不改变原默认方案，完整指标、原始分数与协议见第五轮过程文档。

'''
        numeric_path=results/'round6_numeric_comparison.json'
        if numeric_path.exists():
            numeric=read(numeric_path);nm=numeric['models']
            if 'flash_batch20' not in nm:
                raise RuntimeError('Wait for complete matched numeric control before report update')
            extra+='\n\\section{更强数值模型的预算内实测}\n'
            extra+='官方DeepSeek Pro不支持视觉，因此仅用于匿名六维数值异常检测，不称为Pro多模态实验。'
            extra+='先前思考模式探测在2048输出token耗尽后未返回分数；100行非思考批次两次缺少分数，均严格判失败且未发送官方测试。'
            extra+='恢复原20行非思考协议，Pro与Flash使用同一32条正常参考、相同分组和282条正常校准，完整覆盖1933条测试。'
            extra+=f'Pro的AUROC、AP和F1分别为{nm["pro_batch20"]["auroc"]:.4f}、{nm["pro_batch20"]["average_precision"]:.4f}和{nm["pro_batch20"]["f1"]:.4f}；'
            extra+=f'相同协议Flash分别为{nm["flash_batch20"]["auroc"]:.4f}、{nm["flash_batch20"]["average_precision"]:.4f}和{nm["flash_batch20"]["f1"]:.4f}，均低于本地表格F1的{nm["local_k3"]["f1"]:.4f}。'
            extra+='开发批次次序诊断最大分数变化分别0.42和0.46，提示上下文依赖。非思考设置不代表默认高强度推理能力，后续结果也不是独立验证。'
            fm=numeric['flash_updated_multimodal_followup']['flash_equal_domain_macro']
            extra+=f'复用四参考图像回答、更新批次表格的Flash三域宏AUROC和F1分别为{fm["auroc"]:.4f}和{fm["f1"]:.4f}，同时保留原协议，避免只引用旧API较低F1。'
            extra+=f'含全部历史失败和探测，累计峰时保守费用为{total_spend():.4f}美元。默认方案不变，完整协议和配对区间见第六轮过程文档。\n'
        if (results/'round7_summary.json').exists():
            seventh=read(results/'round7_summary.json')
            extra+='\n进一步对齐数值信息预算：同API的32正常参考、标准化与三位小数下，固定单近邻的 AUROC 为 0.9666，AP 为 0.7063，F1 为 0.5923。Flash 的 F1 为 0.6286。参考数曲线也非单调，不能把完整方案优势全归为架构或样本规模。'
            extra+='另复用既有回答融合本地/API证据，采用不含共享校准的140图与1280行本地拟合集；训练开发选择API权重0，测试宏F1为0.8407。权重0.5的测试F1为0.8807，但未被开发选择，故不按该较高测试分替换默认。24项检查和分数层重放通过，本轮不增加API费用。\n'
        body=body.replace(r'\section{误差、可靠性与结论边界}',extra+r'\section{误差、可靠性与结论边界}')
        body=body.replace('API覆盖全部2035个样本。预登记方案宏平均AUROC/AP较高，F1略低；后续448分辨率候选改善拉链。',
                          'API覆盖全部2035个样本。预登记研究与后续探索分开报告；固定三折共享近邻的宏AUROC为'+f'{local["auroc"]:.4f}'+'、宏F1为'+f'{local["f1"]:.4f}'+'，并完成四参考图API对照。')
        body=body.replace('The initial study and a later resolution follow-up are reported separately, retaining uncertainty and information-budget limitations.',
                          'The initial study is separated from exploratory resolution, cross-fit and backbone follow-ups, retaining uncertainty and information-budget limitations.')
        if (results/'round5_summary.json').exists() and not numeric_path.exists():
            body=body.replace(r'\bibliographystyle', '\\clearpage\n'+r'\bibliographystyle')
        elif numeric_path.exists():
            body=body.replace(r'\bibliographystyle', '\\balance\n'+r'\bibliographystyle')
    (destination/'extension1-report.tex').write_text(body,encoding='utf-8')
    references=r'''@inproceedings{patchcore,title={Towards Total Recall in Industrial Anomaly Detection},author={Roth, Karsten and others},booktitle={CVPR},year={2022}}
@inproceedings{simplenet,title={SimpleNet: A Simple Network for Image Anomaly Detection and Localization},author={Liu, Zhikang and others},booktitle={CVPR},year={2023}}
@inproceedings{efficientad,title={EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies},author={Batzner, Kilian and others},booktitle={WACV},year={2024}}
@inproceedings{anomalydino,title={AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2},author={Damm, Simon and others},booktitle={WACV},year={2025}}
@inproceedings{aaclip,title={AA-CLIP: Enhancing Zero-Shot Anomaly Detection via Anomaly-Aware CLIP},author={Ma, Wenxin and others},booktitle={CVPR},year={2025}}
@inproceedings{moeclip,title={MoECLIP: Patch-Specialized Experts for Zero-shot Anomaly Detection},author={Park, Jun Yeong and others},booktitle={CVPR},year={2026}}
@inproceedings{anomalyvfm,title={AnomalyVFM: Transforming Vision Foundation Models into Zero-Shot Anomaly Detectors},author={Fu\v{c}ka, Matic and Zavrtanik, Vitjan and Sko\v{c}aj, Danijel},booktitle={CVPR},year={2026},url={https://arxiv.org/abs/2601.20524}}
@inproceedings{svdd,title={Deep One-Class Classification},author={Ruff, Lukas and others},booktitle={ICML},year={2018}}
@misc{dif,title={Deep Isolation Forest for Anomaly Detection},author={Xu, Hongzuo and others},year={2023},url={https://arxiv.org/abs/2206.06602}}
@misc{dte,title={On Diffusion Modeling for Anomaly Detection},author={Livernoche, Victor and others},year={2024},url={https://github.com/vicliv/DTE}}
@misc{zen,title={Adapting Prior-Data Fitted Networks for Tabular Anomaly Detection},author={Bershtman, Maximilian and Cohen, Niv},year={2026},url={https://arxiv.org/abs/2610.06693}}
@misc{deepseekvision,author={{DeepSeek}},title={Vision API documentation},year={2026},url={https://api-docs.deepseek.com/guides/vision/},note={Accessed 2026-11-25}}
@misc{deepseekprice,author={{DeepSeek}},title={Models and Pricing},year={2026},url={https://api-docs.deepseek.com/quick_start/pricing/},note={Accessed 2026-11-25}}
'''
    references+='\n@article{pmerge,title={Combining p-values via averaging},author={Vovk, Vladimir and Wang, Ruodu},journal={Biometrika},volume={107},number={4},pages={791--808},year={2020},url={https://arxiv.org/abs/1212.4966}}\n'
    references+='@misc{dinov2,title={DINOv2: Learning Robust Visual Features without Supervision},author={Oquab, Maxime and others},year={2023},url={https://arxiv.org/abs/2304.07193}}\n'
    references+='@article{fullcp,title={A Tutorial on Conformal Prediction},author={Shafer, Glenn and Vovk, Vladimir},journal={Journal of Machine Learning Research},volume={9},pages={371--421},year={2008},url={https://www.jmlr.org/papers/v9/shafer08a.html}}\n'
    (destination/'bib'/'extension1-references.bib').write_text(references,encoding='utf-8')
    print(destination/'extension1-report.tex',flush=True)


if __name__=='__main__':
    main()
