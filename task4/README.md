# 任务 4　无监督疾病判断

[报告 PDF](report/task4-report.pdf) · [报告正文](report/task4-report.md) · [全部图表](report/figures/) · [指标明细](results/task4_model_metrics.csv)

孤立森林在 94 个患病样本中检出 91 个，误报 151 个，ROC-AUC 为 0.9803，平均精确率 AP 为 0.8120。

## 数据准备

在本目录下解压课程提供的 `thyroid.zip`，按下列路径放置文件。目录层级不同时可调整 [配置文件](configs/task4.json)。

- 训练集：`thyroid/thyroid/train-set.csv`
- 测试集：`thyroid/thyroid/test-set.csv`
- 训练集：1,839 行、6 个数值特征，全部为正常样本且不含标签列
- 测试集：1,933 行、6 个数值特征和 `label` 列
- 测试集标签分布：正常 1,839，异常 94
- 测试标签只允许用于最终评价，不能用于标准化、模型拟合、阈值校准或模型选择。

## 安装及复现

在 `task4/` 目录中使用 PowerShell 执行以下命令。最终复核使用 Python 3.13.5 和 CPU，随机种子为 2026。单元测试使用合成数据。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-reproducible.txt
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m dm_task4.run --config configs\task4.json
```

运行后更新 `report/figures/` 和 `results/`，拟合模型、逐样本异常分数和预测与运行摘要保存在 `artifacts/task4/`。

最终数值以 [results/reproducibility.json](results/reproducibility.json)及[逐样本预测](results/test_predictions.csv)为准。2026-12-27已统一稳健协方差对照的CSV、图和报告，历史表单独保留；主孤立森林结论不变。
