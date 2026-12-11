# ZipMap

> **一句话**：线性时间、可流式的状态化重建 + 测试时训练（TTT）；**点云最密**（254 万），位姿次优（2.04%），无颜色输出。

| | |
|---|---|
| 论文 | ZipMap: Linear-Time Stateful 3D Reconstruction via Test-Time Training（CVPR 2026，arXiv [2603.04385](https://arxiv.org/abs/2603.04385)）· [PDF](paper/ZipMap_2603.04385.pdf) |
| 代码 | <https://github.com/Haian-Jin/ZipMap>（clone 到 `third_party/zipmap`，不安装，直接 import） |
| 权重 | `checkpoint_aff_inv.pt` 5.47 GB（HuggingFace `coast01/ZipMap`） |
| 输入 | 多视图 RGB；**不需要内参 / 位姿** |
| 输出 | 位姿 · 内参 · 仿射不变深度 · 点云（**无 RGB**） |
| 适配器 | `src/sota_real_3d_reconstruction/baselines/zipmap.py` |

## 方法

把多视图重建写成「沿序列递推 + 状态压缩」：主干预测每帧的位姿与仿射不变深度，再用**测试时训练**
（Muon 更新、5 步）把当前帧的局部一致性写进状态，使代价随帧数近似线性增长，而不是全局 attention 的平方。
本适配器用官方配置（518 输入、bf16 autocast、TTT 开启、`affine_invariant`）。

## 实测

| 数据集 | 中心 RMSE | 旋转均值 | 相邻 RPE 旋转 | 相邻 RPE 方向 | 点云一致性 中位 / p90 | 点数 | 预处理 | forward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 14 张 | 2.04% | 0.90° | 0.52° | 2.52° | 0.25% / 0.47% | **2,538,200** | 2.57 s | **1.26 s** |
| 7 张 | 0.49% | 0.99° | 0.34° | 0.83° | 0.04% / 0.37% | **1,269,100** | 1.32 s | **0.72 s** |

- 点云：`depth_conf ≥ 0.5` 的像素反投影，外参对齐到第一帧（与官方 demo 一致）；**无 RGB**，统一对比图按高度着色。
- 内参：fx 3384.6 / fy 3331.1（参考 3430.4，−1.33%），见 [calibration.md](../../calibration.md)。

![ZipMap 点云与视锥（14 张）](../../figures/cloud/final_zipmap_images_points_gpu.png)

*14 张：254 万点，几何细节最丰富（管道、机柜边缘都更完整），代价是没有颜色。*

## 优点 / 局限

**优点**

- 点云密度最高（同样置信度阈值下比 VGGT-Omega 多近 8 倍点）。
- 线性时间：帧数增加时耗时增长慢，适合长序列 / 流式。
- 精度在 7 张时接近 VGGT-Omega（0.49%）。

**局限**

- 14 张时精度掉到 2.04%（状态压缩带来的累积漂移），旋转误差 0.90° 是 VGGT-Omega 的 2 倍。
- 不输出颜色，做彩色底图要额外投影回填。
- 5.47 GB 权重 + 518 输入，显存占用高于 VGGT-Omega。

## 适用场景

长序列、需要高密度几何、可接受后期回填颜色 → ZipMap；要彩色点云或最高精度 → VGGT-Omega。

## 复现

```bash
git clone --depth 1 https://github.com/Haian-Jin/ZipMap.git third_party/zipmap
uv run sota-real-3d-reconstruction baseline zipmap --set all --device cuda --tag gpu
```

## 已知问题

- 依赖 `einx / hydra-core / omegaconf / easydict`，以源码目录方式引入，不做 `pip install`（其 pyproject 钉死 torch 版本）。
- 输出 npz 已带内参，供 `sota-real-3d-reconstruction calibration` 汇总。
