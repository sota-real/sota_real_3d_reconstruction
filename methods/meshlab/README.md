# PyMeshLab Screened Poisson（采用）

> **一句话**：MeshLab 2025.7 官方 Python 绑定里的 Screened Poisson 管线——**本项目表面重建的默认方案**，管道细节与贴合度都最好（中位 0.01% / p90 0.07%）。

| | |
|---|---|
| 方法 | Screened Poisson Surface Reconstruction（Kazhdan & Hoppe, ACM TOG 2013） |
| 实现 | `pymeshlab`（MeshLab 2025.7 官方绑定，`uv sync --extra meshlab`） |
| 权重 | 无 |
| 代码 | `methods/meshlab/adapter.py::mlab_poisson` |
| 输入 | **VGGT-Omega**（`images_lite` 7 张）预测位姿 + 预测深度 → 全像素反投影点云（每视角去掉置信度最低 20%）+ 颜色 + 相机光心（法线朝向）；ROI 只取裁剪区域内 223,831 点 |
| 输出 | 网格（顶点色）+ GLB + 点→面指标 |

## 管线

```
点云 + 颜色
  → compute_normal_for_point_clouds(k=16, viewpos=相机光心)     法线一致朝向观测方向
  → compute_selection_point_cloud_outliers(propthreshold=0.8, k=32)   统计离群点去除
  → meshing_remove_selected_vertices()                          删除离群点
  → generate_surface_reconstruction_screened_poisson(depth=10, samplespernode=2,
                                                     scale=1.05, pointweight=6, iters=8)
  → 丢弃非有限顶点 → 从点云最近邻回填顶点色
  → trim_far_geometry(factor=0.08 × bbox 对角线)                裁掉 Poisson 封口外壳
```

关键点：

- **不要只留最大连通分量**：ROI 里机柜、墙、地板、管道互不连通，只留最大分量会把墙和机柜全删掉。改为保留面积 ≥2% 的分量。
- **必须裁壳**：Poisson 在开放边界处封口，近景会出现一层「塑料膜」。按「到点云距离 / bbox 对角线」裁剪最稳。
- `samplespernode=2` + `pointweight=6` 是为了**不让细管道被糊掉**；`depth=10` 是细节与耗时的平衡点。

## 实测（管道 ROI；输入 VGGT-Omega 7 张，ROI 内 223,831 点）

| 指标 | 数值 |
|---|---|
| 点→表面距离 中位 | **0.01%** |
| 点→表面距离 p90 | **0.07%** |
| 顶点 / 面 | 380k / 763k |
| 耗时 | 292 s（CPU；同参数另一次 104 s，随机器负载波动） |
| 全场景（输入 VGGT-Omega 7 张反投影点云，34 万点） | 350k 面，点→表面中位 0.02% |

对比一行（同 ROI）：Open3D Poisson 0.03% / 0.09%（6.5 s）、TSDF 0.04% / 0.09%（0.35 s）、VBGL 0.05% / 0.36%（4.2 s）、RIMLS 0.04% / **1.08%**（已弃用）。
注意 PyMeshLab 版只用 ROI 内的点建面，因此「全场景点→表面」对它无意义（4.92%），比较一律看 ROI 列。

![管道区域四联对比](../../docs/figures/surface/pipes_view_compare.png)

*照片视角：原图 / 点云 / Open3D Poisson（旧）/ TSDF / PyMeshLab。点云列与三种表面的几何输入都是 VGGT-Omega 位姿 + 深度。旧 Poisson 把管道与墙面之间的缝填平了。*

![管道特写三联](../../docs/figures/surface/pipes_hero_compare.png)

*管道特写：原图 / 旧 Poisson / PyMeshLab Screened Poisson。*

![全场景](../../docs/figures/surface/mlab_images_lite_full.png)

*7 张全场景（350k 面；输入 VGGT-Omega 7 张的位姿 + 深度）。*

## 参数表

| 参数 | ROI（管道） | 全场景 | 说明 |
|---|---|---|---|
| `depth` | 10 | 10 | 八叉树深度 |
| `samplespernode` | 2 | 2 | 每个八叉树节点的采样数 |
| `pointweight` | 6 | 6 | 输入点的权重（越大越贴合） |
| `scale` | 1.05 | 1.05 | 包围盒扩张 |
| `iters` | 8 | 8 | 共轭梯度迭代 |
| 离群点阈值 | 0.8 | 0.8 | 0 关闭 |
| 距离裁剪 | 0.08 | 0.008 | × bbox 对角线（全场景放宽以免裁掉薄结构） |

## 优点 / 局限

**优点**：细节最完整、贴合最好、无权重、CPU 可跑、带顶点色；一条管线同时处理 ROI（局部）与全场景。

**局限**：慢（104 s / ROI）；Poisson 本质是「糊面」，单侧观测的结构会被封口（全场景顶部管廊被切成片）；参数对场景尺度敏感。

## 复现

```bash
uv run sota-real-3d-reconstruction surface roi  --set images_lite --methods tsdf,poisson,meshlab --hero \
  --mlab-depth 10 --mlab-spn 2 --mlab-pw 6 --mlab-scale 1.05 --mlab-trim 0.08
uv run sota-real-3d-reconstruction surface full --sets images_lite,images --methods meshlab --mlab-trim 0.008
```

## RIMLS（同库的另一条隐式管线，已弃用）

`meshing` 提供的 RIMLS（隐式 MLS + Marching Cubes）中位 0.04% 看似不差，但 p90 达 **1.08%**，表面破碎、
大量悬空小面，近景完全不可用。保留 `rimls_mesh()` 仅作对照，不进入任何推荐路径。
