# COLMAP · 实测结果

| 数据集 | 注册 | 中心 RMSE | 旋转均值 | 点数 | 平均重投影 | 端到端耗时 |
|---|---:|---:|---:|---:|---:|---:|
| 14 张（伪参考） | 14/14 | 0（参考） | 0° | 3,345 | 0.573 px | **14.0 s** |
| 7 张 | 7/7 | 0.03% | 0.07° | 2,523 | — | 9.1 s |

汇总归档：[metrics.json](metrics.json)（`report` 的输入）。原始指标（与 VGGT-Omega 共用汇总）：`../../../docs/metrics/raw/final_metrics.json`、`../../../docs/metrics/raw/analysis.json`。

图见 [docs/figures](../../../docs/figures/)。
