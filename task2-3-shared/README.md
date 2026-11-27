# 任务二、三共用材料

## 环境和数据

使用 Python 3.10+；依赖清单见 [requirements.txt](requirements.txt)。PyTorch 与 torchvision 应安装与本机 CUDA 或 CPU 环境兼容的一组版本；AutoDL 镜像若已预装，先检查能否导入。将课程原始 `Image_Anomaly_Detection.zip`、`weather.csv` 放在仓库根目录。两者以及下载的 ResNet18 权重均不入库。图像脚本首次使用预训练权重时需要可访问的下载源或本地 PyTorch 缓存。

`notebooks/` 是原 AutoDL 执行记录，原先假设 `training_package/`、`controlled_optimization/` 与数据同目录。仓库提交将图像和天气脚本按任务拆开，故在仓库中执行时请使用各任务 README 的命令；Notebook 中的相对路径需相应更新。

## 代码和实验记录

`scripts/make_figures.py` 为初版两任务合用的绘图脚本；`scripts/runner.py` 是 Notebook 日志运行辅助。`scripts/test_core.py`、`test_optimization.py` 保留了原训练包的检查代码。`docs/` 保留首次训练、受控优化、任务三专项及补充实验的原始分析记录，便于核对初版和最终报告。它们使用原工作区的相对路径，仓库中的机器可读结果则位于 `task2/results/`、`task3/results/`。

## LaTeX 报告

`report/latex/` 包含两个独立报告入口、章节、图表、BibTeX 和调整后的课程样式文件。报告 PDF 已分别放入 `task2/report/`、`task3/report/`。编译源码需要课程提供的 `course-report-template.zip`：先解压模板，把模板的 `styles/acmart.cls`、`fonts/` 中的字体与度量文件以及 `bib/ACM-Reference-Format.bst` 放入 `report/latex/` 对应目录；保留本仓库的 `styles/course-report.sty`、三个 `c70report*.fd` 和 `Unicode.sfd`。随后选择 `task2-report.tex` 或 `task3-report.tex` 作为主文件，用 pdfLaTeX、BibTeX、pdfLaTeX 两次编译。

本仓库不提供原课程数据、模板字体、训练权重、特征库和拟合模型。`results/` 保存轻量指标与逐样本预测；训练得到的模型可按脚本重新生成。
