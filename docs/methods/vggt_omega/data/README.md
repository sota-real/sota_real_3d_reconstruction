# 数据与产物

本方案不单独复制数据；输入与产物统一由仓库的 `data/` 与 `outputs/` 管理。

| 类型 | 路径 |
|---|---|
| 运行产物 | `outputs/report_assets/cloud_vggt_<set>.npz`（点云 + 相机中心 + 深度） |
| 截图 | `docs/figures/cloud/final_images_vggt_points.png`、`docs/figures/pose/final_images_aligned_overlay.png` |

输入数据的坐标 / 字段约定见 [docs/io_contract.md](../../../io_contract.md)。
