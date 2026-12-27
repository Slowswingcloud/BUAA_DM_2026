# BUAA 数据挖掘 2026

## 必做任务一、四

- [任务一：图像无监督聚类](task1/README.md)（[报告 PDF](task1/report/task1-report.pdf)）
- [任务四：无监督疾病判断](task4/README.md)（[报告 PDF](task4/report/task4-report.pdf)）

两题均附完整图表和指标明细，可在各自目录下按 README 独立运行。

## 必做任务二、三

- [任务二：图像异常检测](task2/README.md)（[报告 PDF](task2/report/task2-report.pdf)）
- [任务三：时间序列预测](task3/README.md)（[报告 PDF](task3/report/task3-report.pdf)）
- [共用环境、Notebook 与报告 LaTeX 源码](task2-3-shared/README.md)

两项任务的初版、受控优化和补充验证分别保留；原始课程数据、预训练权重与拟合模型不纳入仓库。

## 拓展任务一

工业图像与六维甲状腺表格的统一异常检测：模态适配、正常参考近邻评分、独立正常校准与三折集成。两类数据没有样本配对。

## 报告与结果

- [研究报告 PDF](extension1/report/extension1-report.pdf)
- [拓展一历史分工建议 PDF](extension1/report/division-of-work.pdf)
- [完整复现步骤](extension1/README.md)
- [最终结果与限制](extension1/docs/current-results.md)
- [方法调研](extension1/docs/research.md)与[实验过程](extension1/docs/lab-notebook.md)
- [认证源代码包与核验文件](https://github.com/Slowswingcloud/BUAA_DM_2026/releases/tag/extension1-v1.0.0)

完整 2,035 条官方测试样本，三个数据域等权平均：

- **默认本地三折方案**：AUROC **0.9909**，AP **0.9269**，F1 **0.8793**。
- **DeepSeek Flash 更新后协议**：AUROC **0.9832**，AP **0.8522**，F1 **0.8302**。

F1 使用固定正常尾部阈值 alpha=0.05。用户确认以 DeepSeek 官方 API 实测为验收标准；保留原始协议、Pro 数值实验、同四图与同32条数值参考对照。完整方案的参考信息量不同，后续研究已观察过原测试结果；不能据此声称普遍 SOTA。未被开发选择的高分候选未替换默认模型。

按任务分组验收：任务一/四10项、任务二/三17项、拓展一24项；拓展一另有默认模型原始输入恢复核验及融合证据重放。累计 DeepSeek API 保守费用上界 **0.829724 美元**，包含失败尝试。

## 团队确认分工

- **张栩涛**：必做任务一、四；贡献1/3（约33.33%）。
- **朱胥锦**：必做任务二、三；贡献1/3（约33.33%）。
- **吴本昭**：选做拓展一；贡献1/3（约33.33%）。

贡献比例由团队明确确认，严格为1:1:1、总和100%。正式带学号分工PDF随课程提交包提供；拓展一目录中的旧建议版为历史资料。

## 最终修正与提交

2026-12-27已修正任务三的严格十分钟时间窗，剔除24个跨重复/断档的验证窗口，并重新训练初版、优化候选和滚动验证。任务四采用统一可复核的对照表、图和逐样本预测，精确环境锁文件随任务提供。修订代码、CSV和PDF相互对应。

旧extension1-v1.0.0 Release仅为拓展一历史认证快照；完整课程以main分支中的各任务最新报告和课程正式提交包为准。

## 数据与复现

使用课程提供的原始 `Image_Anomaly_Detection.zip` 与 `thyroid.zip`，放在仓库根目录。依赖、GPU环境、模型下载及恢复命令见 [extension1/README.md](extension1/README.md)。编译课程模板报告另需原始 `course-report-template.zip`。

只重放已发布的分数证据，不需要数据、密钥或付费API：

```powershell
python extension1/scripts/replay_evidence_fusion.py --tag reproduction
```

上述命令仍需安装项目的 NumPy/scikit-learn 等依赖；这项分数重放不等同于重新提取图像特征。完成原始数据准备后可运行全部协议测试：

```powershell
python -m unittest discover -s extension1/scripts -p 'test_*.py'
```

密钥、本地环境、原始课程数据、模型权重、特征缓存与序列化模型不进入版本控制。已保存的API回执用于复核结果与累计预算；重新汇总或重放不会发起付费请求。

## 发布来源

拓展一代码与结果来自已核验的第七轮源代码包，相关默认代码、冻结参数及预测保持原快照，完整证据见 [provenance](extension1/provenance/README.md)。任务一至四为后续团队上传内容，任务三和四已按最终核查修订。本仓库覆盖四项必做及选做拓展一。
