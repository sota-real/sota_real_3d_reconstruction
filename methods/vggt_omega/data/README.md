# 数据与产物

本方案不单独复制数据；输入与产物统一由仓库的 `data/` 与 `methods/vggt_omega/outputs/` 管理。

| 类型 | 路径 |
|---|---|
| 运行产物 | `methods/vggt_omega/outputs/final_<set>_vggt_points.png`、`timing_vggt.json`（点云缓存见共享 `outputs/cache/recon_cache.pkl`） |
| 截图 | `docs/figures/cloud/final_images_vggt_points.png`、`docs/figures/pose/final_images_aligned_overlay.png` |

输入数据的坐标 / 字段约定见 [docs/io_contract.md](../../../docs/io_contract.md)。
