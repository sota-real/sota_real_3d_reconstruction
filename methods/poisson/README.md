# Open3D Poisson

> **一句话**：Open3D 自带 Poisson，几秒出结果，适合**快速预览**；但会把管道与墙面之间的缝隙填平，近景不如 PyMeshLab 版。

| | |
|---|---|
| 方法 | Poisson Surface Reconstruction（Kazhdan et al. 2006） |
| 实现 | `open3d.geometry.TriangleMesh.create_from_point_cloud_poisson` |
| 代码 | `methods/poisson/adapter.py` |
| 输入 | **VGGT-Omega**（`images_lite` 7 张）32 万导出预算点云 `result.points`（363,419 点，全场景）+ 法线（朝最近相机）；ROI 对比图只是从裁剪相机渲染同一张网格 |
| 输出 | 网格 + GLB + 点→面指标 |

## 两条用法

| 函数 | 参数 | 用途 |
|---|---|---|
| `poisson_mesh()` | depth 9 / 密度 2% 裁剪 / 只留最大分量 | 快速预览、报告里的整体形状图 |
| `optimized_poisson_mesh()` | depth 10 / 密度 1% / Taubin 平滑 8 次 / 简化和色 | 早期「优化」路线，留作对照 |

法线朝向：对每个点找最近相机中心（向量化），把法线翻到朝向相机的一侧。

## 实测（管道 ROI 视角；输入 VGGT-Omega 7 张导出点云 363,419 点，全场景重建）

| 指标 | 数值 |
|---|---|
| 点→表面距离 中位 / p90 | 0.03% / 0.09% |
| 顶点 / 面 | 117k / 224k |
| 耗时 | ~4 s |

同 ROI 排名：PyMeshLab 0.01% / 0.07%（104 s）> **Open3D Poisson 0.03% / 0.09%（4 s）** > TSDF 0.04% / 0.09%（0.3 s）。

## 为什么近景不行

Poisson 的目标是**水密**表面：点云稀疏或有缺口的地方会被「补」出来。管道与墙面之间只有十几厘米的缝，
在这些区域点很少，重建结果把缝糊成了一片，近景一眼就能看出不真实。

![管道区域对比](../../docs/figures/surface/pipes_view_compare.png)

*第 3 个面板是 Open3D Poisson：管道与背板之间的空隙被填平。*

## 优点 / 局限

**优点**：几秒出结果、无需权重、API 简单；整体形状正确，适合做「有没有明显错误」的快速检查。

**局限**：糊缝、细节弱于 PyMeshLab；`create_from_point_cloud_poisson` 只接受一个朝向参考点（本项目已改为向量化多相机朝向）。

## 复现

```bash
uv run sota-real-3d-reconstruction surface roi --set images_lite --methods poisson
uv run sota-real-3d-reconstruction reconstruct --method vggt --surface --glb auto --no-show    # 快速预览
```
