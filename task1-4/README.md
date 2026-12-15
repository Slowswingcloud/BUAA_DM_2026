# 数据挖掘导论 2026 大作业：任务 1 与任务 4

本仓库用于完成以下两项课程作业：

- 任务 1：图像无监督聚类
- 任务 4：基于正常训练样本的无监督疾病判断

两项任务共用一个 Python 环境。实验结果见
[`docs/RESULTS.md`](docs/RESULTS.md)。可直接并入课程报告的任务 1 与任务 4 正文见
[`reports/REPORT_TASKS_1_4.md`](reports/REPORT_TASKS_1_4.md)。

## 已核验的数据

在本 README 所在目录执行所有命令。将课程提供的 `Cluster.zip` 和 `thyroid.zip` 分别解压到 `Cluster/` 和 `thyroid/`，核对下列路径。若解压后的目录层级不同，可在 `configs/task1.json` 和 `configs/task4.json` 中修改输入路径。单元测试使用合成数据，可在解压前运行。

### 任务 1

- 图片目录：`Cluster/Cluster/dataset/`
- 标签映射：`Cluster/Cluster/cluster_labels.json`
- 图片数量：600
- 真实类别：6 类，每类 100 张
- 标签只允许在聚类完成后用于外部评价，不能参与特征学习、降维、聚类或超参数选择。

### 任务 4

- 训练集：`thyroid/thyroid/train-set.csv`
- 测试集：`thyroid/thyroid/test-set.csv`
- 训练集：1,839 行、6 个数值特征，全部为正常样本且不含标签列
- 测试集：1,933 行、6 个数值特征和 `label` 列
- 测试集标签分布：正常 1,839，异常 94
- 测试标签只允许用于最终评价，不能用于标准化、模型拟合、阈值校准或模型选择。

## 仓库结构

```text
.
├── configs/                 # 两项任务的可复现实验配置
├── docs/                    # 实验结果
├── src/dm_assignment/
│   ├── task1/               # 图像聚类代码
│   └── task4/               # 疾病异常检测代码
├── tests/                   # 数据、指标和防泄漏测试
├── reports/
│   ├── figures/             # 报告图表（运行后生成）
│   └── tables/              # 报告表格（运行后生成）
└── artifacts/               # 特征、模型和中间产物（不提交）
```

课程数据、作业说明、中间模型和生成结果默认不提交到 Git，以控制仓库体积并避免分发课程材料。

## 环境约定

- Python 3.10 或更高版本，本次实验使用 Python 3.12 和 CPU
- 依赖声明位于 `pyproject.toml`
- 所有实验使用固定随机种子，配置文件记录数据路径、模型参数和输出路径

## 安装

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## 运行

```powershell
.\.venv\Scripts\python.exe -m dm_assignment.task4.run --config configs\task4.json
.\.venv\Scripts\python.exe -m dm_assignment.task1.run --config configs\task1.json
```

任务 1 在聚类结果固定后读取 `cluster_labels.json`。任务 4 仅用正常训练数据拟合模型并校准阈值，所有模型的阈值固定后才计算测试指标。报告中的图片由上述命令在本地生成，运行后可打开报告查看。

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## 生成结果

- `reports/tables/task1_model_metrics.csv`
- `reports/tables/task4_model_metrics.csv`
- `reports/figures/task1/`：投影图、列联热力图、簇代表样本
- `reports/figures/task4/`：ROC/PR、混淆矩阵、分数分布、特征分布、PCA 和阈值敏感性
- `artifacts/task1/`：特征缓存和聚类分配
- `artifacts/task4/`：已拟合模型、异常分数和预测结果
