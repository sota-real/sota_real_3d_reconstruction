# COLMAP

> **一句话**：经典增量式 SfM，本项目的**伪参考**（14 张 14/14 注册，平均重投影 0.573 px）；只给稀疏点，稠密 MVS 本机不可用。

| | |
|---|---|
| 论文 | Structure-from-Motion Revisited（CVPR 2016）+ Comparative Evaluation of Hand-Crafted and Learned Local Features（CVPR 2017） |
| 代码 / 依赖 | `pycolmap>=3.10`（wheel **不含 CUDA**）· 系统 `colmap 3.12.6`（apt，同样 "without CUDA"） |
| 权重 | 无 |
| 输入 | 多视图 RGB；**不需要内参 / 位姿**（自带 BA 标定） |
| 输出 | 位姿 · 内参 + 畸变 · 稀疏点（RGB）· track / 重投影误差 |
| 适配器 | `src/sota_real_3d_reconstruction/recon/colmap.py` |

## 方法

SIFT 特征 + exhaustive matching → 两视图几何（本数据接近平面，放宽 `max_H_inlier_ratio=0.95`、
`init_min_tri_angle=4°`）→ 增量式注册 + 局部/全局 BA → 三角化。输出每张图的位姿、内参（`SIMPLE_RADIAL`）
与稀疏点（3D 点带 track 长度与重投影误差）。

## 实测

| 数据集 | 注册 | 中心 RMSE | 旋转均值 | 相邻 RPE 旋转 | 点数 | 平均重投影 | 端到端耗时 |
|---|---|---:|---:|---:|---:|---:|---:|
| 14 张（参考） | 14/14 | 0（参考） | 0° | 0° | 3,345 | 0.573 px | **14.0 s** |
| 7 张 | 7/7 | 0.03% | 0.07° | 0.02° | 2,523 | — | 9.1 s |

**稳定性**：7 张重复 3 次，2 次稳定（0.03% / 0.07°），**1 次退化**（34% / 72.6°，仅 1,757 点，Cholesky 失败）。
所以 7 张的 COLMAP 结果不能当成真值，只用来交叉验证前馈模型。

![COLMAP 稀疏点云（14 张）](../../figures/cloud/final_images_colmap_points.png)

*14 张：3,345 个稀疏点 + 视锥。*

![VGGT-Omega 与 COLMAP 对齐叠加](../../figures/pose/final_images_aligned_overlay.png)

*对齐叠加：绿 = COLMAP 点 1% 轨迹跨度内有 VGGT-Omega 点（94.6%），红 = 更远。*

## 稠密 MVS 为什么没进表

`patch_match_stereo` **只有 CUDA 实现**，而本机两个来源都不带 CUDA：

```
pycolmap 4.2.1   -> pycolmap.has_cuda == False
apt colmap 3.12.6 -> "This program was built without CUDA"
```

要补齐稠密对比，需在带 CUDA 的 COLMAP 上跑：

```bash
colmap image_undistorter --image_path data/images --input_path <sparse/0> \
  --output_path colmap_dense --output_type COLMAP
colmap patch_match_stereo --workspace_path colmap_dense --workspace_format COLMAP \
  --PatchMatchStereo.geom_consistency true
colmap stereo_fusion --workspace_path colmap_dense --workspace_format COLMAP \
  --input_type geometric --output_path colmap_dense/fused.ply
```

本项目已预留：`reconstruct_with_colmap(..., workspace=...)` 会保留 `database.db / images / sparse`，可直接接上面三步。

## 优点 / 局限

**优点**：完全可解释（重投影误差、track 长度都是可读的）、无权重、CPU 可跑、标准 COLMAP 模型可导出到任何工具链；
是**唯一能给出内参与畸变系数**的经典方法。

**局限**：弱纹理 / 重复纹理场景依赖手工特征；7 张会退化；耗时随帧数增长；稠密 MVS 需要 CUDA。

## 复现

```bash
uv run sota-real-3d-reconstruction evaluate --device cuda            # 生成/复用缓存（含 14 张 COLMAP 参考）
uv run sota-real-3d-reconstruction evaluate --stability              # 7 张重复运行稳定性检查
uv run sota-real-3d-reconstruction calibration --export-any3r --refresh-colmap   # 保留 sparse 并导出 Any3R 标定
```
