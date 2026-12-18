# ZipMap · 实测结果

| 数据集 | 中心 RMSE | 旋转均值 | 点云一致性 中位 / p90 | 点数 | forward |
|---|---:|---:|---:|---:|---:|
| 14 张 | 2.04% | 0.90° | 0.25% / 0.47% | **2,538,200** | **1.26 s** |
| 7 张 | 0.49% | 0.99° | 0.04% / 0.37% | **1,269,100** | **0.72 s** |

汇总归档：[metrics.json](metrics.json)（`report` 的输入，合并下面两个 gpu 文件）。原始指标：本目录 `zipmap_metrics_images_gpu.json`、`zipmap_metrics_images_lite_gpu.json`（另有旧格式 `zipmap_metrics.json`、`zipmap_metrics_gpu.json`）。

图见 [docs/figures](../../../docs/figures/)。
