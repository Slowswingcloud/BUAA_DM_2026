# 任务二：图像异常检测

对课程 `Image_Anomaly_Detection.zip` 中的 hazelnut、zipper 分别建立预训练 ResNet18 局部特征记忆库。初版采用最大图块分数；优化阶段在验证集比较 256/384 像素及 top-1/3/5 汇总，再在三个随机种子上补充验证。

## 复现入口

从仓库根目录运行。先按[共用环境说明](../task2-3-shared/README.md)准备依赖、原始数据及 ResNet18 权重。

```bash
python task2/scripts/initial/image_anomaly.py --data Image_Anomaly_Detection.zip --out runs/image --device auto
python task2/scripts/optimized/image_optimize.py --data Image_Anomaly_Detection.zip --out optimized_runs/image --device auto
python task2/scripts/optimized/supplement_image.py --data Image_Anomaly_Detection.zip --out supplementary_runs/image --device auto
```

也可参考[初版 Notebook](../task2-3-shared/notebooks/AutoDL_运行任务2和3.ipynb)和[优化 Notebook](../task2-3-shared/notebooks/受控优化_AutoDL.ipynb)。它们保留 AutoDL 原执行目录假设，迁入本仓库后应按上面的路径调整命令。不要使用随机初始化权重的流程检查结果作为正式实验。

## 已保存结果

- [初版指标](results/initial/metrics.json)与[逐图预测](results/initial/predictions.csv)
- [受控优化候选、选型和测试指标](results/optimized/experiments.json)与[逐图预测](results/optimized/predictions.csv)
- [三个随机种子的验证结果](results/validation/image_stability.json)
- [任务二报告 PDF](report/task2-report.pdf)及[共用 LaTeX 源码](../task2-3-shared/report/latex/task2-report.tex)

优化版测试 F1：hazelnut 0.966、zipper 0.875；zipper 的误报从初版 9 张降至 3 张，异常检出仍为 14/15。首次测试结果已用于错误分析，因此后续测试对照属于探索性比较。热力图按单图归一化，只用于缺陷位置展示。
