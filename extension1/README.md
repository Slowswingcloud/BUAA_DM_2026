# 拓展一：跨模态异常检测

代码仓库：https://github.com/Slowswingcloud/BUAA_DM_2026 。认证源代码包与基线包见 [GitHub Release](https://github.com/Slowswingcloud/BUAA_DM_2026/releases/tag/extension1-v1.0.0)；本文件新增仓库入口和最新指标，历史快照核验文件保留原含义。

本工程完成课程拓展一：对工业图像和甲状腺六维表格数据使用统一的异常检测框架。两种数据没有样本配对，因此不做图像与病人记录的拼接或配对融合。

已完成方法调研、数据审计、两轮表格搜索、图像尺度探索、官方测试和当前 DeepSeek Flash API 的 2035 个同样本测试。详细结果以 `docs/current-results.md` 和 `results/` 的真实运行文件为准。

当前固定三折共享近邻宏AUROC/AP/F1为 **0.9909/0.9269/0.8793**；更新后Flash协议为 **0.9832/0.8522/0.8302**。历史四参考图加原单行表格协议为 **0.9834/0.8500/0.8040**，仍保留作对照。三个分折的宏F1均值0.8824、标准差0.0040。WRN/DINO融合较高测试分数候选F1=0.8989未被开发选择，仍为待独立验证候选。同四张图的DINO图像F1低于API，不能把全正常库方案的胜出说成纯架构全面胜出。第五轮受控对照及未胜出的密度/分类头/全conformal结果见 `docs/round5-results.md`。

预登记主方案三域宏平均 AUROC/AP/F1 为 0.9854/0.8968/0.7932；DeepSeek 为 0.9787/0.8479/0.8040。第三轮 448 分辨率候选为 0.9896/0.9047/0.8116，但属于首次本地测试已观察后的探索性结果，不能替代原研究的独立性。不能据这些结果宣称全面超过所有前沿模型。

## 环境与运行

本机已验证 Python：`C:\Users\25580\anaconda3\envs\torch\python.exe`；PyTorch 2.7.1+cu118、torchvision 0.22.1+cu118、scikit-learn 1.7.2、transformers 4.57.1，RTX 4060 Laptop GPU 8GB。

从数据集根目录运行。原始 `Image_Anomaly_Detection.zip`、`thyroid.zip` 放在根目录，不需要手动解压；编译报告还需要原始 `course-report-template.zip`。

可直接使用本机现成环境。重新安装时先按自己的 CUDA 条件安装对应 PyTorch，再安装 `extension1/requirements.txt`。本次完整版本快照见 `results/environment.json`。

```powershell
$py = 'C:\Users\25580\anaconda3\envs\torch\python.exe'
& $py extension1/scripts/audit_data.py
& $py extension1/scripts/download_weights.py
& $py extension1/scripts/extract_image_features.py --backbone wide_resnet50_2 --size 224
& $py extension1/scripts/run_images.py --backbone wide_resnet50_2 --size 224 --tag reproduction
& $py extension1/scripts/run_tabular.py --seed 2026 --round 2 --tag reproduction
& $py extension1/scripts/evaluate_holdout.py --folders images_wide_resnet50_2_224_seed2026_reproduction/hazelnut images_wide_resnet50_2_224_seed2026_reproduction/zipper tabular_round2_seed2026_reproduction
```

原始 ZIP 保持原样；模型权重、特征缓存、结果和日志统一存放在 `extension1/` 内。
已发布结果有冻结保护。使用 `--tag` 为复现实验创建新目录，不覆盖原始证据。

## 干净代码包恢复当前默认模型

拟合模型与特征缓存被忽略，不随代码包发布。保留冻结指标的目录不能直接当成已包含模型。恢复默认三折模型时：

```powershell
& $py extension1/scripts/download_weights.py --models wide_resnet50_2
& $py extension1/scripts/extract_image_features.py --backbone wide_resnet50_2 --size 448
& $py extension1/scripts/rebuild_crossfit_models.py --k 3 --install
& $py extension1/scripts/verify_crossfit_inference.py
```

重建先在独立目录恢复，核对原开发及全部官方测试的分数与决策，再安装被忽略的模型文件。历史划分、冻结哈希、指标和预测不改写。默认K3从发布的 `results/crossfit_memory_indices_k3.json` 恢复原训练时选中的图像/patch位置，而不重新进行容易被GPU舍入放大的贪心选择；这份学习后索引不含像素或特征向量。表格按固定配置重拟合。特征缓存只允许耗时与设备元数据不同，权重、变换、数据及PyTorch版本仍核对；浮点变化以预先规定的分数容差和完整决策检查验证，不宣称从原图重提特征后逐位一致。

后续实验若要从缺少拟合模型的代码包重跑，用独立后缀，例如：

```powershell
& $py extension1/scripts/fetch_dinov2.py
& $py extension1/scripts/extract_dinov2.py
& $py extension1/scripts/replay_followup.py --study dino --tag reproduction
& $py extension1/scripts/replay_followup.py --study density --tag reproduction
& $py extension1/scripts/replay_followup.py --study classifier --tag reproduction
& $py extension1/scripts/replay_followup.py --study full_conformal --tag reproduction
```

可选study还包括`four_reference`和`reference_variation`，所有后续重跑均不发付费API请求。DINO重跑前先恢复默认三折模型；使用重跑的DINO模型时将 `UnifiedDinoDetector` 的 `experiment` 指定为带同一后缀的目录。

## 复现实验范围

- 表格第一、二轮：分别使用 `--round 1`、`--round 2`，种子为 2026、2027、2028。六次有效搜索合计 435 次候选评估，包含重复配置；`tabular_seed2026` 是被替代的行级划分试运行，不用于结论。
- 图像编码器：`resnet18` 与 `wide_resnet50_2`；224 为初始研究，448 为第三轮尺度探索。提取与训练脚本中的 `--size` 必须一致。
- 固定正常建库轨道和使用训练异常标签进行参数选择的轨道分开保存，不能混称为完全无监督。
- 官方测试首次打开前的配置哈希见 `results/first_study_registry.json`；后续试验各自保存冻结记录。

## 统一原始输入推理

```python
import sys
sys.path.insert(0, "extension1/scripts")
from unified_detector import UnifiedAnomalyDetector

# 224 对应最初冻结研究；448 对应探索性第三轮候选。
detector = UnifiedAnomalyDetector(
    image_experiment="images_wide_resnet50_2_448_seed2026",
    table_experiment="tabular_round2_seed2026",
    image_track="selected_labelled_validation",
)
image_result = detector.predict("image", "example.png", category="zipper")
table_result = detector.predict("tabular", [[0.1, -0.2, 0.3, 0.0, 0.5, -0.1]])
```

表格示例仅演示输入形状；实际输入为原始六个特征，标准化由已拟合模型完成。输出含异常分数、正常尾部 p 值和决策，p 值不是患病概率。若使用带 `--tag` 的复现目录，将构造器中的实验目录名相应加上后缀。

## 2026 异常专用模型对照

```powershell
& $py extension1/scripts/fetch_frontier_assets.py
& $py extension1/scripts/run_anomalyvfm.py --stage development
& $py extension1/scripts/run_anomalyvfm.py --stage holdout
```

下载作者固定代码树与固定 Hugging Face checkpoint，校验 SHA256。仅加载最小官方 decoder/PEFT 代码，CLIP 由标准配置初始化后严格加载全部权重键，避免重复下载基础模型。该模型是 AnomalyVFM-CLIP，不是生成式 MLLM，也不是 AnomalyVFM 的全部骨干型号。

## DeepSeek API 对照与费用控制

本次已获得用户明确的数据外发授权，累计上限 1 美元。凭据由根目录 `reader.local.env` 的 `DEEPSEEK_API_KEY` 或同名环境变量读取；`.gitignore` 排除密钥文件。别名为 `deepseek-flash`，提示和参考样本见 `results/deepseek_flash/frozen_plan.json`。

```powershell
& $py extension1/scripts/probe_deepseek.py
& $py extension1/scripts/run_deepseek.py --stage prepare --max-cost-usd 1
& $py extension1/scripts/run_deepseek.py --stage development --workers 2 --max-cost-usd 1
& $py extension1/scripts/run_deepseek.py --stage calibration --workers 8 --max-cost-usd 1
& $py extension1/scripts/run_deepseek.py --stage holdout --workers 12 --max-cost-usd 1
& $py extension1/scripts/run_deepseek.py --stage summarize
& $py extension1/scripts/compare_frontier.py
& $py extension1/scripts/compare_frontier.py --image-size 448
```

已成功样本会跳过；所有历史尝试费用均计入总额，不确定中断按发送前上界预留。HTTP 客户端不自动重试，网络失败可显式追加 `--retry-failed-once --max-attempts 2`，必要时第三次最多为 3。不能同时启动两个 API 阶段；始终等待前一个命令结束，以共用同一费用账本。

最初单参考协议总计 2476 次尝试、2427 个有效样本（50 开发、342 校准、2035 测试），保守费用约 0.4305 美元。49 次失败/不确定尝试全部保留；最后三个域测试覆盖均为 100%。费用是按峰时价格与已知缓存命中信息的保守估计，包含早期中断预留，不等于账户发票。后续协议与该协议共享累计 1 美元上限；最新全局费用见 `results/round4_summary.json`，不能将新实验目录当成新额度。跨进程锁防止多个运行器同时占用账户预算。

## 第四轮：三折共享近邻与检索参考

这是首次官方测试已经观察后的探索。预先固定 K=3 为主方案，K=2/5 和 GMM 为消融；不根据测试结果重新选折数或阈值。两种模态共享最近邻正常性、各折尾部 p 校准和 `min(1,2*mean(p))` 合并。具体交换性条件、五折分辨率失败和结果见 `docs/round4-results.md`。

```powershell
foreach ($foldCount in @(3,2,5)) {
    & $py extension1/scripts/run_crossfit.py --k $foldCount --stage fit
    & $py extension1/scripts/run_crossfit.py --k $foldCount --stage holdout
}
& $py extension1/scripts/verify_crossfit_inference.py
& $py -m unittest discover -s extension1/scripts -p 'test_*.py'
```

```python
from unified_crossfit_detector import UnifiedCrossfitDetector
detector = UnifiedCrossfitDetector(k=3, table_expert="knn")
image_result = detector.predict("image", "example.png", category="zipper")
table_result = detector.predict("tabular", [[0.1, -0.2, 0.3, 0.0, 0.5, -0.1]])
```

四图 API 方案从原 140 张正常图库中用固定 WRN224 全局余弦相似度检索四图；查询标签不参与。无损 WebP 每次校验解码 RGB 像素完全相等。2225 条不变的表格回答复用原缓存，新增费用为零。原 PNG 连接失败保留在独立目录。每阶段必须先结束，再开始下一阶段；有失败时先有限重试补齐开发/校准，再开启或继续测试。

```powershell
& $py extension1/scripts/run_deepseek.py --variant retrieved4_webp --stage prepare --max-cost-usd 1
& $py extension1/scripts/run_deepseek.py --variant retrieved4_webp --stage development --workers 2 --max-cost-usd 1
& $py extension1/scripts/run_deepseek.py --variant retrieved4_webp --stage calibration --workers 2 --max-cost-usd 1
# 如有网络失败：同一阶段显式追加 --retry-failed-once --max-attempts 2 --workers 1
& $py extension1/scripts/run_deepseek.py --variant retrieved4_webp --stage holdout --workers 2 --max-cost-usd 1
& $py extension1/scripts/run_deepseek.py --variant retrieved4_webp --stage summarize
& $py extension1/scripts/compare_frontier.py --image-size 448 --api-experiment deepseek_flash_retrieved4_webp
& $py extension1/scripts/compare_crossfit.py
& $py extension1/scripts/compare_crossfit.py --api-experiment deepseek_flash_retrieved4_webp
& $py extension1/scripts/build_round4_report.py
```

后续稳定性与表征尝试：`run_crossfit_robustness.py --seed 2027/2028` 分别运行 `--stage prepare/fit/holdout`，最后运行 `--stage summarize`。仅改变三折划分，核心/开发集与每折模型种子固定。`run_pmerge_ablation.py` 依次运行 `--stage prepare/development/holdout`；按训练开发平衡准确率选择一种共享 p 合并规则，测试结果不反向选规则。

```powershell
& $py extension1/scripts/fetch_dinov2.py
& $py extension1/scripts/extract_dinov2.py
& $py extension1/scripts/run_dino_crossfit.py --stage prepare
& $py extension1/scripts/run_dino_crossfit.py --stage fit
& $py extension1/scripts/run_dino_crossfit.py --stage holdout
& $py extension1/scripts/verify_dino_inference.py
& $py extension1/scripts/build_round4_report.py
```

DINOv2 下载前固定公开版本并校验权重 SHA256，不执行远程模型代码。比较单独 DINO 与三种融合权重；每个候选的正式测试全部保留。`UnifiedDinoDetector(recipe="development")` 默认读取开发选择；目前选中 `wrn_baseline`。显式指定 `recipe="fusion_wrn0.25"` 可运行较高测试分数的探索候选，但该候选尚未得到独立验证，不能把它当作开发集已选中的方法。

## 检查与报告

```powershell
& $py extension1/scripts/test_protocol.py
& $py extension1/scripts/verify_inference.py
& $py extension1/scripts/verify_inference.py --image-size 448
& $py extension1/scripts/build_report.py
& $py extension1/scripts/build_pdf_report.py
& $py extension1/scripts/compile_report.py
```

编译使用课程提供的双栏模板、字体和参考文献样式。`compile_report.py` 直接运行 pdfLaTeX、BibTeX 和重复编译，兼容本机 latexmk 的 Perl 启动问题。最终 PDF 在 `report/extension1-report.pdf`；LaTeX 源在 `report/latex/extension1-report.tex`。图表在 `report/figures/`。

## 实验约束

1. 测试标签仅用于预先冻结的方法评估，不用于训练、阈值选择或模型选择。
2. 纯正常训练和使用图像训练异常标签的设置分别报告。表格训练集没有患病标签，不引入测试患病样本。
3. 所有变换只拟合训练部分；校准正常样本独立于拟合样本。
4. 用同一检测接口处理两种模态，但允许图像编码器和表格预处理不同。共享接口不等于已经证明共享参数或跨模态迁移有效。
5. 比较当前多模态模型时，记录具体模型版本、提示、样本、推理设置和指标；不同数据集和不同任务的论文分数不能直接作胜负比较。

## 文档

第七轮同32数值参考与本地/API证据融合见 `docs/round7-reference-fusion.md`。`run_same32_numeric.py --stage prepare/evaluate`先冻结后评估，已完成目录不会覆盖；融合采用独立的prepare、development、holdout阶段。`replay_evidence_fusion.py --tag 新后缀`只读取已发布证据矩阵，重做开发选择和五权重校准，无需API或忽略的拟合模型；此路径是分数层复现，不能等同于从原图恢复140图专家。默认模型和原始输入接口保持原K3。

第六轮数值API跟进见 `docs/round6-api-followup.md`。完整结果可用 `python extension1/scripts/run_smallbatch_numeric_api.py --model pro --stage summarize`（Flash同理）和 `compare_numeric_followup.py` 重新汇总，不产生API请求。`prepare`仅本地准备；`development/calibration/holdout`为收费阶段，仍遵守所有目录累计1美元上限，已完成请求会跳过。不要删除历史费用回执后重置预算。

- `docs/research.md`：方法调研、原始来源、适用条件和实施优先级。
- `docs/design.md`：两种模态的异同、统一方法、不可识别的配对关系及答辩要点。
- `docs/protocol.md`：数据划分、模型选择、阈值、指标及前沿水平验证条件。
- `docs/lab-notebook.md`：实验过程、结果、失败及下一步。
- `docs/current-results.md`：主方案、完整 API 对照、区间与结果解释。
- `docs/round4-results.md`：三折共享近邻、折数失败消融、更强检索参考 API 对照与最新总费用。
- `docs/round5-results.md`：相同四图参考预算、变异归一化、密度专家、共享分类头和全conformal的受控结果与失败分析。
- `docs/round6-api-followup.md`：Pro/Flash相同20行数值协议完整测试，思考截断和100行缺失分数的失败记录，更新后的Flash三域对照。
- `docs/round7-reference-fusion.md`：同32条数值参考、参考数量曲线、独立校准的本地/API证据融合与未选中候选。
- `docs/api-comparison.md`：API 数据外发范围、模型、费用与提示协议。
- `results/data_audit.json`：数据清单、文件哈希及重复检查。
- `results/frontier_paired_comparison.json`：预登记主方案与 API 的同样本配对结果。
- `results/frontier_paired_comparison_448.json`：第三轮尺度探索与同一 API 结果的比较。

## 三人分工与交付检查

- **吴本昭：图像与表征。** 负责WRN/DINO特征、近邻记忆库与融合消融，复现两类图像结果，演示原始图像推理；交付特征/权重来源、分辨率与正常参考预算说明，区分开发选择和测试中较高分候选。
- **张栩涛：表格与统一校准。** 负责六维数据审计、重复记录分组、kNN/GMM、三折p合并与折数失败解释；复现甲状腺混淆矩阵和三个划分的稳定性，说明统一原则及误报/漏报取舍。
- **朱胥锦：前沿对照与报告。** 负责论文来源、DeepSeek协议与全局费用账本、样本ID对齐和配对区间，维护过程文档及课程PDF；交付结论边界、复现说明和答辩材料。

姓名由团队提供，以上为建议安排；学号暂留待补，实际贡献说明由三人确认。独立分工附件见 `report/division-of-work.pdf`。

## 本地代码审阅包

第七轮更新包为 `deliverables/extension1-review-package-round7.zip`；保留第六轮历史包。用 `verify_api_followup_package.py --archive-name extension1-review-package-round7.zip`核对相同默认管线、API全量、同32参考全部12预测和融合全部五权重的证据重放，结果写入同名核验sidecar。它没有重新从头运行GPU提特征。

最新第六轮代码包为 `deliverables/extension1-review-package-round6.zip`。旧默认管线的干净恢复认证仍绑定原ZIP哈希；新包验证其默认推理代码、冻结选择和历史预测与认证基线逐字节相同，并重新核对新增API完整覆盖、指标、协议匹配和全部费用账本。它不是第二次从头GPU提特征的认证。对应核验脚本为 `verify_api_followup_package.py`，sidecar为同名 `.verification.json`。

`package_submission.py` 按白名单生成 `deliverables/extension1-review-package.zip`，包含代码、文档、小型实验结果、冻结记忆库位置索引和报告；不包含密钥、本地环境、原始数据、权重、特征缓存或序列化模型文件。保留API费用回执，复制项目不会丢失本次累计预算记录。该命令不会创建或推送外部仓库。

`verify_submission_package.py --tag 一个新的目录后缀` 在保留的独立目录解压当前审阅包，从无特征缓存、无拟合模型、无密钥状态恢复默认三折管线并核对预测。同一份已校验公开权重和原始ZIP只读使用，不重复下载，不产生API费用。这验证本机相同环境中的恢复流程，不等同于已验证所有硬件和操作系统。

首次干净恢复曾发现：GPU特征差异约0.002会被贪心记忆库选择放大，导致一个测试判定改变。因此现在明确发布并恢复训练后选中位置，不再承诺仅凭随机种子即可重选出完全相同记忆库。既有缓存中的重建分数差为零；重新提取特征后的完整恢复以小幅数值容差和全部决策一致为标准。DINO后续的重放核对基于既有特征缓存，本次干净包恢复完整核验范围是默认K3管线。

共同验收：完整2035样本覆盖；测试标签不参与选配置；默认方案与明确命名的探索候选分开；代码、指标、预测、冻结记录及报告一致。若采集新的独立测试数据，应先冻结待验证候选与指标，再统一评估，不反向修改现有测试样本来提高成绩。
