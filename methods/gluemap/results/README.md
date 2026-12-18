# GLUEMAP · 实测结果

| 数据集 | 中心 RMSE | 旋转均值 | 点云一致性 中位 / p90 | 点数 | 端到端耗时 |
|---|---:|---:|---:|---:|---:|
| 14 张 | 2.66% | **0.84°** | 0.15% / 0.36% | 24,195 | **37.4 s** |
| 7 张 | 0.47% | 2.01° | 0.24% / 2.32% | 12,397 | 10.7 s |

汇总归档：[metrics.json](metrics.json)（`report` 的输入，合并两个数据集）。原始指标：本目录 `gluemap_metrics_images.json`、`gluemap_metrics_images_lite.json`。

图见 [docs/figures](../../../docs/figures/)。
