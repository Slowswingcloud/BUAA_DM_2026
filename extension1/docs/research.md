# 跨模态异常检测方法调研与组合设计

检索日期：2026-11-25。覆盖经典方法、深度方法、视觉基础模型、视觉语言模型、生成式多模态模型与表格基础模型。以下按方法家族组织可行性，不声称穷尽全部论文或算法组合。论文发布与开源实现状态分开核验；出现“待复现”不表示已得到该论文性能。

## 问题边界

题目提供两个工业图像类别与六维甲状腺表格，既没有样本配对，也没有共同实体。可以统一的是正常性学习、异常评分与决策校准；无法从现有数据识别图像与病人特征的联合分布。因此 RGB+点云的成对融合、跨模态对比学习或共同缺陷文本对齐不能直接套用。将图像 patch 和表格特征机械拼在一起会制造不存在的对应关系。

## 可直接共享的统计检测器

- **邻居距离与局部密度：kNN、LOF。** 对任意固定维度的特征向量评分，图像使用局部或全局表示，表格使用标准化向量。适合正常参考库；需检验维数和尺度。初版已实现 kNN、局部半径校正和 LOF。实现语义核查：[scikit-learn 离群检测文档](https://scikit-learn.org/stable/modules/outlier_detection.html)。
- **隔离方法：Isolation Forest、Deep Isolation Forest。** 隔离路径与距离方法形成互补；DIF 通过随机深表示扩展划分空间。初版实现原始 Isolation Forest，DIF 为待复现候选。[DIF 原论文](https://arxiv.org/abs/2206.06602)。
- **单类边界：One-Class SVM、Deep SVDD。** 前者核边界适合小样本；后者通过紧致表示学习正常区域，需要避免表示塌缩和预训练差异。已实现 OCSVM，Deep SVDD 待实验。[Deep SVDD 原论文](https://proceedings.mlr.press/v80/ruff18a.html)。
- **概率密度与子空间：收缩协方差、GMM、PCA 重建。** 可共同作用于模态编码器输出。初版均已实现；不能以全局高斯假设代替图像局部异常的建模。
- **边际尾部与 copula：ECOD/COPOD 类。** 对特征极端值敏感，但可能忽略相关性破坏。初版为自实现经验双尾分数加外侧延拓，不冒充 ECOD/COPOD 原版。[PyOD 官方模型目录](https://pyod.readthedocs.io/en/latest/pyod.models.html)。

## 图像局部与深特征方法

- **PatchCore，CVPR 2022。** 使用预训练局部特征和正常记忆库，coreset 降低推理开销。最适合作为可解释强基线。当前实现为 PatchCore 风格变体：整图 resize、固定随机投影、子采样候选上的 k-center、无原论文邻居重加权，不能声称原版精确复现。[原论文](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html)。
- **SimpleNet，CVPR 2023。** 在特征空间合成异常并训练判别器，可将同类原则用于表格特征；高斯噪声未必模拟真实疾病。候选实施方向为统一特征扰动判别，而非把自实现称为 SimpleNet 复现。[原论文](https://openaccess.thecvf.com/content/CVPR2023/html/Liu_SimpleNet_A_Simple_Network_for_Image_Anomaly_Detection_and_Localization_CVPR_2023_paper.html)。
- **EfficientAD，WACV 2024。** 通过教师学生特征差异及重建捕获异常，部署快但需要训练专用学生。若局部记忆库时延过高再进入实施队列。[原论文](https://openaccess.thecvf.com/content/WACV2024/html/Batzner_EfficientAD_Accurate_Visual_Anomaly_Detection_at_Millisecond-Level_Latencies_WACV_2024_paper.html)。
- **AnomalyDINO，WACV 2025。** 冻结 DINOv2 的局部表示与邻居匹配，不依赖语言即可形成强对照。其原理和表格邻域检测兼容，优先级高。[原论文](https://arxiv.org/abs/2405.14529)、[官方实现](https://github.com/dammsi/AnomalyDINO)。
- **Dinomaly，CVPR 2025。** 多类别无监督视觉异常检测候选，可与每类独立参考库比较。属于视觉多类别统一，不代表已经解决图像与表格的统一。[官方实现](https://github.com/guojiajeremy/Dinomaly)。
- **DINOv3 与空间建模，2026。** 基础表示升级、局部空间约束与邻域依赖值得验证。官方权重的访问权限、模型规模需先检查；不能把未下载的编码器写为已测试。[DINOv3 官方代码](https://github.com/facebookresearch/dinov3)、[空间自回归原论文](https://arxiv.org/abs/2603.02974)。

## 视觉语言模型及近期异常专用模型

- **AnomalyCLIP / AA-CLIP。** 文本正常/异常锚点与局部视觉表征对齐；需核验预训练任务是否包含本题图像类别。AA-CLIP 的适配器、训练数据和权重状态单独记录，不将通用 CLIP 零样本提示等同于其结果。[AA-CLIP 官方实现](https://github.com/Mwxinnn/AA-CLIP)、[CVPR 2025 论文](https://openaccess.thecvf.com/content/CVPR2025/papers/Ma_AA-CLIP_Enhancing_Zero-Shot_Anomaly_Detection_via_Anomaly-Aware_CLIP_CVPR_2025_paper.pdf)。
- **MoECLIP，CVPR 2026。** patch 级专家路由与低秩适配是近期可参考的专家组合思路。官方 README 给出训练/测试流程及 ViT-L/14-336 的基础权重准备，尚需确认可直接用于本题的已训练任务权重。[官方实现](https://github.com/CoCoRessa/MoECLIP)、[论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Park_MoECLIP_Patch-Specialized_Experts_for_Zero-shot_Anomaly_Detection_CVPR_2026_paper.pdf)。
- **AnomalyVFM，CVPR 2026。** 使用生成合成图像训练低秩适配与异常分割头；已核验官方仓库提供 Hugging Face 已训练模型，包含 DINOv2、CLIP、SigLIP2、RADIO 等路线。适合作为 2026 异常专用基础模型对照；它本身不是生成式 MLLM。[原论文](https://arxiv.org/abs/2601.20524)、[官方实现](https://github.com/MaticFuc/AnomalyVFM)。
- **AnomalyGPT，AAAI 2024。** 异常检测组件与视觉语言生成结合，训练来源影响零样本可比性；完整 ImageBind 与 Vicuna 依赖对本机 8GB 显存不友好。保持为架构参考和资源评估项。[官方实现](https://github.com/CASIA-LMC-Lab/AnomalyGPT)。
- **当前通用生成式 MLLM。** 需选定具体可访问版本，固定正常参考图、提示和输出评分。Qwen3.5 的官方 4B 模型卡可验证模型为图文模型，但 4B 资源版本不能自动代表旗舰模型水平。[官方模型卡](https://huggingface.co/Qwen/Qwen3.5-4B)。后续还需检查截至检索日的更新版本及本机资源可行性。

## 表格结构学习与基础模型

- **条件依赖／遮盖重建。** 用其余五维预测一维，以标准化条件残差检测“数值正常但关系异常”的记录；与图像上下文预测具有共同原理。当前先实现 ExtraTrees 的逐维条件残差，后续比较小型神经网络。[ICL 原论文](https://openreview.net/pdf/067e5071eee6bb0a62c48953456a5c12e7469b55.pdf)。
- **扩散、去噪与噪声强度估计：DTE / DDAE。** 可作用于表格或图像编码特征，理论统一性较好；需验证小样本六维数据是否值得训练更复杂网络。[DTE 官方实现](https://github.com/vicliv/DTE)、[DDAE 论文](https://arxiv.org/abs/2508.00758)。
- **ZEN / FOCUS，2026 预印本。** 冻结或适配 PFN 表征后做邻居评分，与图像深特征记忆库思路直接呼应。官方仓库有代码和配置，但论文仍处于评审阶段；权重访问、Python 版本与预训练污染要记录。[原论文](https://arxiv.org/abs/2610.06693)、[官方实现](https://github.com/Maximilianb1/zen-focus-tabular-anomaly-detection)。
- **uLEAD-TabPFN，2026 预印本。** 利用 PFN 估计依赖与不确定性，适合作为条件残差的强模型候选。六维数据是否获益需实测。[原论文](https://arxiv.org/abs/2604.20255)。
- **TaskBridge，2026 预印本。** 将异常识别转化为虚拟监督任务，借用通用表格基础模型的上下文学习能力。近期方法候选，尚未完成代码与运行环境核验。[原论文](https://arxiv.org/abs/2609.36968)。
- **OFA-TAD，ICML 2026。** 用可迁移邻域距离模式实现多表格任务通用检测，支持“统一正常性证据而非强行统一原始语义”的设计方向。[正式论文页](https://proceedings.mlr.press/v306/li26du.html)。

## 不适用或需额外数据的方法

- 图像与点云的 RGB/3D 融合需要配对三维数据，本题没有。
- 图像与表格的 CLIP 式语义对齐需要真实成对实体或有意义的共同标签，不能用随机配对替代。
- 医疗问答式 MLLM 无法仅凭 feature_1 到 feature_6 恢复指标名称、单位、正常参考区间。若将数字渲染为图表交给模型，只能作为明确限定的数值模式检测实验，不能称为医学知识诊断。
- 不从 thyroid 测试标签推导病理规则，也不把这些标签转写为提示示例。

## 组合假设与实施顺序

1. **共享正常性框架。** 模态适配器加局部/全局正常分布专家，再用正常校准集统一输出尾部 p 值。允许每个域有独立统计参数；“方法统一”与“权重共享”分开声明。
2. **局部与全局互补。** patch 的小缺陷信号加全局的形态变化信号，融合权重仅在图像训练开发集选择；必须与单独 patch 基线比较，验证是否只是增加噪声。
3. **几何与依赖互补。** 距离、局部密度、GMM 和条件残差覆盖不同异常；使用训练正常样本生成关系破坏、单维偏移、范围扩展三类验证异常，检验最坏家族表现与宏平均。
4. **表示升级优先于盲目加深检测器。** 先比较 ResNet 与 DINO，再决定是否训练统一小头；避免仅凭参数规模判断效果。
5. **前沿对照独立进行。** 异常专用基础模型与生成式 MLLM 分别测试；结果需可追溯到样本级输出。专用检测分数超过某个小型 MLLM 不足以证明达到旗舰多模态模型的全部能力。

## 前沿对照的度量限制

MMAD 的官方维护说明明确区分七任务问答平均分、异常判别的 balanced accuracy 和二分类 AUROC，并限制正常参考及训练来源。它可用于理解 MLLM 检测的局限，不能把其公开数字与本题三域 AUROC 直接相减。[MMAD 官方协议与榜单](https://github.com/jam-cc/MMAD/blob/main/LEADERBOARD.md)。本工程已完成同样本 DeepSeek Flash 及 AnomalyVFM-CLIP 对照；该范围不能推导为对所有最新模型的普遍 SOTA 结论。

## 第四轮补充：正常参考检索与跨折校准

- **MoXpert。** 作者实现包含正常参考检索和多专家判别流程。适合检验“API 只见一张正常图”的比较限制；本工程只借鉴正常参考检索，不复现其完整知识、推理和决策专家。固定 WRN224 余弦检索四图，图库与原本地140正常拟合图一致，不读取查询标签。[作者仓库](https://github.com/Ed1sonChen/MoXpert)。
- **AD-Copilot。** 作者提供异常专用多模态模型、数据及视觉上下文比较流程，可作为后续更强专用模型候选。尚未运行，不列为已测基线或已胜出模型。[作者仓库](https://github.com/jam-cc/AD-Copilot)。
- **p 值均值合并。** 任意依赖下，普通算术均值一般不能直接作为有效合并 p 值；本实验固定使用 `min(1,2*mean(p))`。该结论要求各分量 p 本身有效，不能自动修复样本依赖、重复记录或不交换的数据。[Vovk & Wang 原论文](https://arxiv.org/abs/1212.4966)。
- **2025 交叉 conformal 异常检测。** B_aKC+ 结合折划分、集成与采样，为本轮折划分设计提供相关背景。本实现是固定近邻/GMM加二倍均值合并，不能称作 B_aKC+ 的完整复现。[Garg & Majumder, PMLR266](https://proceedings.mlr.press/v266/garg25a.html)。
- **有限分辨率。** 图像核心170张正常图若分五折，每折34张，合并 p 最小值为 `2/35≈0.05714`，在固定0.05阈值下必然无报警。实验应保留这一失败，而不能仅展示高 AUROC 或按测试结果修改阈值。主三折在官方后续结果前固定，二折和五折仅作消融。
- **固定次序统计量合并。** 上述Vovk/Wang作者稿引言给出Rüger的 `K/r*p_(r)`；三折中位数取r=2，对应1.5倍中位数。最大p对应r=K，Bonferroni对应r=1。各规则在分量有效时允许任意依赖，数据驱动选择仍需额外论证。[作者稿](https://sas.uwaterloo.ca/~wang/papers/2019Vovk-Wang-BIOM.pdf)。
- **DINOv2 实测补充。** 使用Meta公开facebook/dinov2-small固定版本，448整图的最终单位化patch token，和WRN进行正常近邻评分融合；单独特征、三种融合权重和开发选择均已实现并测试。它是视觉表征，不是生成式MLLM，不代表DINO最新版本或原AnomalyDINO的完整复现。[作者实现](https://github.com/facebookresearch/dinov2)、[公开模型](https://huggingface.co/facebook/dinov2-small)。

## 第五轮补充：归纳密度、监督读出与全 conformal

- **归纳式经验尾部与直方图。** 参考ECOD/HBOS思路实现训练拟合CDF/直方图、平滑及越界延伸。查询批次不能改变已拟合分布；该条件经过批次不变性测试。它们不是PyOD原实现的完全复现，尤其原ECOD路径可将查询与训练拼接重估CDF，二者的部署假设需区分。[ECOD作者源码](https://github.com/yzhao062/pyod/blob/master/pyod/models/ecod.py)、[HBOS源码](https://github.com/yzhao062/pyod/blob/master/pyod/models/hbos.py)。
- **Gaussian KDE。** 固定训练拟合带宽候选及三种尺度变换，与近邻、LOF、GMM做九折与三开发划分比较。[scikit-learn官方文档](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KernelDensity.html)。
- **有监督统一读出。** 任务允许监督设置，因此图像使用已有训练异常，表格使用训练来源伪异常，比较共享Logistic/RBF SVM/ExtraTrees。验证信号来源必须说明，不能把伪异常称为真实疾病标签。
- **完整conformal排名。** 在正常假设下，将查询单独加入参考池，对所有样本使用对排列等变的留一评分。实现只更新被查询改变的近邻/检索参考分数，并与暴力重算对照。有效性以交换性为条件；本题重复采样来源和预训练污染并未完全审计。[Shafer与Vovk，JMLR2008](https://www.jmlr.org/papers/v9/shafer08a.html)。

## 第七轮补充：参考预算、专家证据与部署假设

- **同数值参考预算。** 本地仅用与API完全相同的32条正常记录、标准化统计、三位小数和282条正常校准，比较精确邻居、局部半径、LOF和收缩协方差。固定主1NN的AUROC与Flash接近，F1较低；k=5/10敏感性也完整保留，不倒换主设置。另做32至1280条固定参考次序曲线，F1不单调。详情见第七轮过程文档。
- **本地/API证据组合。** 对独立于校准拟合的本地分数与API分数，以训练正常开发分布作asinh标准化，三域共享开发选择的API权重。开发选中权重0；0.5的较高测试F1保留为未选中候选，未替换默认。没有增加API调用。
- **DIF部署路径审计（2026-11-26）。** 重新核验[作者源码](https://raw.githubusercontent.com/xuhongzuo/deep-iforest/main/algorithms/dif.py)：所读main版本的转换函数在查询批次上重新拟合StandardScaler，同长度输入路径也可能直接返回训练表示。这与本项目要求的归纳式单条输入不变性不同。尚未执行该源码或声称DIF复现；后续若采用，应区分原协议与仅训练拟合尺度的变体，并验证单条/批次和同长度不同输入。原理仍来自[作者论文](https://arxiv.org/abs/2206.06602)，这一审计不证明DIF方法普遍无效。
