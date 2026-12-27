# 任务三：下一时刻 CO2 预测

使用 `weather.csv` 中过去 12 个十分钟时刻的 21 项指标预测下一时刻 CO2。按时间顺序划分 70%/15%/15%，仅用训练段拟合标准化参数；严格检查12个历史间隔与目标之间均为10分钟，剔除24个跨重复/断档的验证窗口。初版比较持续值、岭回归、GRU 和 LightGBM；受控优化比较历史特征与 L1/L2 目标，补充三折滚动时间验证。

## 复现入口

从仓库根目录运行。依赖与数据准备见[共用说明](../task2-3-shared/README.md)。

```bash
python task3/scripts/initial/weather_train.py --data weather.csv --out runs/weather --epochs 30 --device auto
python task3/scripts/optimized/weather_optimize.py --data weather.csv --out optimized_runs/weather
python task3/scripts/optimized/supplement_weather.py --data weather.csv --out supplementary_runs/weather
```

AutoDL 的[初版 Notebook](../task2-3-shared/notebooks/AutoDL_运行任务2和3.ipynb)和[优化 Notebook](../task2-3-shared/notebooks/受控优化_AutoDL.ipynb)保留原执行目录假设，迁入仓库后应按上面的路径调整命令。

## 已保存结果

- [初版指标](results/initial/metrics.json)与[逐窗口预测](results/initial/predictions.csv)
- [四个优化候选、选型和测试指标](results/optimized/experiments.json)与[逐窗口预测](results/optimized/predictions.csv)
- [三折滚动验证结果](results/validation/weather_rolling.json)
- [任务三报告 PDF](report/task3-report.pdf)及[共用 LaTeX 源码](../task2-3-shared/report/latex/task3-report.tex)

优化版 LightGBM V3 的测试 MAE/RMSE 为 1.8394/3.3629 ppm，持续值基线为 1.9507/3.5079 ppm。V3 三折验证 MAE 略优，但后两折 RMSE 较高。首次测试结果已参与错误分析，后续测试比较属于探索性证据。


## 最终时间轴修正

2026-12-27已按原始时间边界重做全部初版、优化和滚动验证：训练18293、验证3906、测试3930窗口。`scripts/temporal_windows.py`要求所有12个相邻间隔均为600秒，兼容课程CSV的斜杠日期格式。最终仍按验证MAE选中multiscale_l1，测试MAE/RMSE为1.8394/3.3629 ppm。

固定核心依赖见[requirements-reproducible.txt](requirements-reproducible.txt)，完整运行版本与结果哈希见[results/reproducibility.json](results/reproducibility.json)，时间轴审计见[results/time_grid_audit.json](results/time_grid_audit.json)。旧记录保存在`results/history_before_time_grid/`，不作为修正后的正式结果。
