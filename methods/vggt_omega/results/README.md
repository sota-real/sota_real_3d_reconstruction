# VGGT-Omega · 实测结果

| 数据集 | 中心 RMSE | 旋转均值 | 相邻 RPE 旋转 | 相邻 RPE 方向 | 点云一致性 中位 / p90 | 点数 | forward |
|---|---:|---:|---:|---:|---:|---:|---:|
| 14 张 | **0.29%** | **0.40°** | **0.26°** | 0.57° | 0.06% / 0.31% | 323,806 | **1.09 s** |
| 7 张 | 0.25% | 0.34° | 0.16° | 0.45° | 0.06% / 0.71% | 363,419 | **0.49 s** |

汇总归档：[metrics.json](metrics.json)（`report` 的输入）。原始指标（与 COLMAP 共用一份汇总）：`../../../docs/metrics/raw/final_metrics.json`、`../../../docs/metrics/raw/analysis.json`、`../../../docs/metrics/raw/metrics.json`。

图见 [docs/figures](../../../docs/figures/)。
