# Any3R · 实测结果

| 数据集 | 相机输入 | 中心 RMSE | 旋转均值 | 点云一致性 中位 / p90 | 点数 | forward |
|---|---|---:|---:|---:|---:|---:|
| 14 张 | COLMAP 标定 | 5.12% | 2.39° | 0.15% / 0.53% | 1,955,425 | **0.77 s** |
| 14 张 | 无标定 84° | 5.08% | 2.43° | 0.15% / 0.53% | 1,955,423 | 0.83 s |
| 7 张 | COLMAP 标定 | 1.72% | 3.76° | 0.17% / 0.69% | 977,713 | **0.38 s** |
| 7 张 | 无标定 84° | 1.70% | 3.79° | 0.15% / 0.67% | 977,712 | 0.40 s |

汇总归档：[metrics.json](metrics.json)（`report` 的输入，合并四个分项）。原始指标：本目录 `any3r_metrics_images_{calib,fov}.json`、`any3r_metrics_images_lite_{calib,fov}.json`；内参探针 `any3r_intrinsics_probe.json`。

图见 [docs/figures](../../../docs/figures/)。
