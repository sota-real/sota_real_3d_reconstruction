# Open3D TSDF · 实测结果

| 实现 | 点→表面 中位 / p90 | 顶点 / 面 | 耗时 |
|---|---|---|---|
| Uniform TSDF | 0.04% / 0.09% | 268k / 535k | **0.3 s** |
| VoxelBlockGrid | 0.05% / 0.36% | 118k / 222k | 4.2 s |

汇总归档：[metrics.json](metrics.json)（`report` 的输入，取管道 ROI 条目）。原始指标（三方案同表）：`../../../docs/metrics/raw/surface_roi_pipes_metrics.json`。

图见 [docs/figures](../../../docs/figures/)。
