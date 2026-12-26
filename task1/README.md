# 任务 1　图像无监督聚类

[报告 PDF](report/task1-report.pdf) · [报告正文](report/task1-report.md) · [全部图表](report/figures/) · [指标明细](results/task1_model_metrics.csv)

三种聚类方法对 600 张图像得到相同划分，匹配准确率为 1.0000，轮廓系数为 0.5738。

## 数据准备

在本目录下解压课程提供的 `Cluster.zip`，按下列路径放置文件。目录层级不同时可调整 [配置文件](configs/task1.json)。

- 图片目录：`Cluster/Cluster/dataset/`
- 标签映射：`Cluster/Cluster/cluster_labels.json`
- 图片数量：600
- 真实类别：6 类，每类 100 张
- 标签只允许在聚类完成后用于外部评价，不能参与特征学习、降维、聚类或超参数选择。

## 安装及复现

在 `task1/` 目录中使用 PowerShell 执行以下命令。实验使用 Python 3.12 和 CPU，随机种子为 2026。单元测试使用合成数据。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m dm_task1.run --config configs\task1.json
```

运行后更新 `report/figures/` 和 `results/`，图像特征、聚类分配与运行摘要保存在 `artifacts/task1/`。
