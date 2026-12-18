# GLUEMAP

> **一句话**：把经典全局 SfM 的几何约束外包给前馈 backbone；精度接近 ZipMap（2.66%），但耗时 37 s、只输出 SIFT 稀疏点。

| | |
|---|---|
| 论文 | Global Structure-from-Motion Meets Feedforward Reconstruction（CVPR 2026，arXiv [2605.26103](https://arxiv.org/abs/2605.26103)）· [PDF](paper/GLUEMAP_2605.26103.pdf) |
| 代码 | <https://github.com/colmap/gluemap>（需自己的环境：Ceres / pybind11 扩展 + 多个 backbone） |
| 权重 | Pi3 / SALAD / VGGSfM 等 backbone，见上游 `INSTALL.md` |
| 适配器 | `methods/gluemap/adapter.py` |
| 输入 | 多视图 RGB；不需要内参 / 位姿 |
| 输出 | 位姿 · COLMAP 内参 · SIFT 稀疏点 |

## 方法

前馈 backbone 提供相机与深度先验，GLUEMAP 把它们组织成**全局** SfM 问题：先检索式配对、再用可微的全局
BA 求解位姿，最后三角化 SIFT 特征得到稀疏点。本项目的做法是**只读它的 COLMAP 稀疏模型**做评估，
不在本项目环境里重跑 GLUEMAP。

## 实测

| 数据集 | 中心 RMSE | 旋转均值 | 相邻 RPE 旋转 | 相邻 RPE 方向 | 点云一致性 中位 / p90 | 点数 | 端到端耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 14 张 | 2.66% | **0.84°** | 0.70° | 2.94° | 0.15% / 0.36% | 24,195 | **37.4 s** |
| 7 张 | 0.47% | 2.01° | 0.27° | 0.49% | 0.24% / 2.32% | 12,397 | 10.7 s |

- 耗时含特征提取 / 检索 / 全局 BA（端到端封装），与「纯 forward」不可直接比。
- 内参由网络分辨率反推，fx 3265.5（−4.80%），是各方案里最不准的，见 [calibration.md](../../docs/calibration.md)。
- 稀疏点带 SIFT 颜色，重投影误差可由 `pycolmap.Reconstruction.compute_mean_reprojection_error()` 直接读取。

![GLUEMAP 稀疏点云（14 张）](../../docs/figures/cloud/final_gluemap_images_points.png)

*14 张：2.4 万 SIFT 三角化点。几何正确但非常稀疏，不适合直接做表面重建。*

## 优点 / 局限

**优点**

- 旋转精度好（0.84°），在 7 张时中心误差 0.47%。
- 输出的是**标准 COLMAP 模型**：可导出、可用 COLMAP 工具链、可直接看重投影误差，工程上最「可解释」。
- 全局求解，长序列不会有局部窗口的漂移。

**局限**

- 慢：37 s / 14 张，是前馈方法的 30 倍。
- 点云稀疏（2.4 万），不能直接出表面。
- 内参不可靠（−4.8%）。
- 环境重（Ceres、多个 backbone），需要独立 venv。

## 适用场景

需要「可导出、可审计、带重投影误差」的 SfM 结果，或者要在已有 COLMAP 工具链里插入一个更好的位姿初始化 → GLUEMAP。

## 复现

```bash
# 在 GLUEMAP 自己的环境里跑出 COLMAP 模型（详见 docs/baselines.md）
python demo.py --config configs/example.yaml --images_path data/images \
  --write_path methods/gluemap/outputs/gluemap_images --skip_doppelgangers --coarse_only

# 回到本项目：只做评估与截图
uv run sota-real-3d-reconstruction baseline gluemap \
  --sparse methods/gluemap/outputs/gluemap_images/coarse_triangulated --set images --wall 37.4
```

## 已知问题

- `coarse` 目录只有位姿没有点；要有点云必须用 `coarse_triangulated`（会先写点再因 pycolmap/pyceres ABI 停止，位姿与点仍然有效）。
- 只读评估意味着**不测它的推理计时**，表中 37.4 s 是手工记录的端到端墙钟时间。
