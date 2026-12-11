# 共享指标 JSON

这里放**跨方案**、被根 [README.md](../../README.md) 直接引用的指标，作为证据保留。

| 文件 | 内容 | 被谁引用 |
|---|---|---|
| `final_metrics.json` | VGGT-Omega / COLMAP 在 14 / 7 张上的位姿、点云、点数 | README §3、§4 |
| `analysis.json` | 同上，另含耗时字段 | README §3 |
| `metrics.json` | VGGT-Omega / COLMAP 的早期缓存指标 | README §3 |
| `calibration.json` | 各方案内参 / 焦距 / 视场对比 | [../calibration.md](../calibration.md) |
| `surface_roi_pipes_metrics.json` | PyMeshLab / Open3D Poisson / TSDF 在管道 ROI 的点→面指标 | README §5 |
| `new_surface_metrics.json` | 早期表面方案对照 | README 附 |

**方案专属指标**不在这里，而在各方案文件夹：

- `../methods/<name>/results/`：ZipMap、Any3R
- `../appendix/methods/<name>/results/`：GLUEMAP、ABot
