# TSDF（Uniform / VoxelBlockGrid）

> **一句话**：体素深度融合，**秒级**出网格，只重建有深度观测的地方——所以管道与墙面之间的缝能保留下来；细节不如 Poisson，但速度是它的 300 倍。

| | |
|---|---|
| 方法 | Truncated Signed Distance Function 融合（Curless & Levoy 1996） |
| 实现 | Open3D 0.20：legacy `UniformTSDFVolume` / Tensor `VoxelBlockGrid` |
| 代码 | `methods/tsdf/adapter.py` |
| 输入 | **VGGT-Omega**（`images_lite` 7 张）预测位姿 + 预测深度 + 预测内参（`CameraView`）+ 包围盒 / voxel；深度图直接 RGB-D 积分，不经点云 |
| 输出 | 网格 + GLB + 点→面指标 |

## 两种实现

| 实现 | 函数 | 特点 |
|---|---|---|
| Uniform（legacy） | `tsdf_mesh(rgbd_views, origin, length, voxel)` | 固定立方体、最快（ROI 0.3 s）；内存 = (length/voxel)³ |
| VoxelBlockGrid（Tensor，0.20） | `voxel_block_grid_mesh(result, voxel=0.004)` | 稀疏块，内存随观测区域增长；小场景反而更慢（块分配开销 4.2 s） |

注：Open3D 0.20 的 `ScalableTSDFVolume` 对本数据的积分结果为空，因此 legacy 版用 `UniformTSDFVolume` + 显式包围盒。

输入是 VGGT-Omega 缓存经 `recon/rgbd.py::build_rgbd()` 组装的 RGB-D：颜色缩放到深度分辨率、置信度低于 20% 分位的深度置 0（无效）、
`depth_trunc = 99.5% 分位 × 1.2`。体素默认由「深度图 1 像素在该区域的实际尺度」自动估计（管道直径约 27 px）。

## 实测（管道 ROI；输入 VGGT-Omega 7 张深度图，ROI 内对应 223,831 深度点）

| 实现 | 点→表面 中位 / p90 | 顶点 / 面 | 耗时 |
|---|---|---|---|
| Uniform TSDF（voxel 自动 ≈0.007） | 0.04% / 0.09% | 268k / 535k | **0.3 s** |
| VoxelBlockGrid（voxel 0.004） | 0.05% / 0.36% | 118k / 222k | 4.2 s |

同 ROI：PyMeshLab 0.01% / 0.07%（104 s）、Open3D Poisson 0.03% / 0.09%（4 s）。

## 优点 / 局限

**优点**：极快、可增量（新帧直接积分）、只在有观测处生成表面（不封口）；天然带颜色。

**局限**：细节受体素分辨率限制；体素内存三次方增长（全场景 0.01 体素约 2 GB）；VoxelBlockGrid 在稀疏小场景有块开销；
TSDF 需要**深度图**，所以只能接 VGGT-Omega / Any3R / DA3 这类输出深度的方案。

## 复现

```bash
uv run sota-real-3d-reconstruction surface roi  --set images_lite --methods tsdf
uv run sota-real-3d-reconstruction surface roi  --set images_lite --methods vbgl --tag vbgl
uv run sota-real-3d-reconstruction surface full --sets images_lite --methods tsdf --full-voxel 0.01
```

## 参数建议

| 场景 | 体素 | 说明 |
|---|---|---|
| 管道 / 阀门近景 | 0.005–0.008（世界单位，随场景尺度） | 默认自动估计 |
| 全场景 14 张 | 0.01 | 约 2 GB 内存、秒级 |
| 需要更高细节 | 用 PyMeshLab Poisson，不要一味减小体素 | 体素减半 → 内存 ×8 |
