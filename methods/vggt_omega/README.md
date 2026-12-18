# VGGT-Omega

> **一句话**：一次 forward 同时给出每张图的位姿、内参和稠密深度，是本项目**针孔数据上的精度基准**（0.29% / 0.40°）。

| | |
|---|---|
| 论文 | VGGT-Ω（arXiv [2605.15195](https://arxiv.org/abs/2605.15195)，2026）· [PDF](paper/VGGT-Omega_2605.15195.pdf) |
| 代码 | <https://github.com/facebookresearch/vggt-omega>（本项目以 uv git 依赖引入） |
| 权重 | `vggt_omega_1b_512.pt`，4.3 GB（魔搭 `facebook/VGGT-Omega`） |
| 许可 | 代码与权重遵循上游许可（研究用途限制见其 MODEL_LICENSE） |
| 输入 | 多视图 RGB；**不需要内参 / 位姿** |
| 输出 | 位姿 · 内参 · 深度 + 置信度 · RGB 点云 |
| 适配器 | `methods/vggt_omega/adapter.py` |

## 方法

1.1 B 参数的 ViT 主干，把 S 张图切成 patch 序列，交替做 reference-view 与 global attention；
一次前向回归出每帧的相机参数（`pose_enc`）、深度图与深度置信度。512 输入、balanced 长宽比，参数在
`methods/vggt_omega/adapter.py` 里按「原图 → 裁剪 → 缩放 → padding」的逆变换还原到原图像素。

## 实测

| 数据集 | 中心 RMSE | 旋转均值 | 最大旋转 | 相邻 RPE 旋转 | 相邻 RPE 方向 | 点云一致性 中位 / p90 | 导出点数 | 预处理 | forward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 14 张 | **0.29%** | **0.40°** | 0.60° | **0.26°** | 0.57° | 0.06% / 0.31% | 323,806 | 3.04 s | **1.09 s** |
| 7 张 | 0.25% | 0.34° | 0.42° | 0.16° | 0.45° | 0.06% / 0.71% | 363,419 | 1.48 s | **0.49 s** |

- 内参：fx = 3438.9 px（参考 3430.4，**+0.25%**），主点在图心，见 [calibration.md](../../docs/calibration.md)。
- 计时：只计 forward，CUDA 同步后取 3 次最小值，不含加载与预热（`sota-real-3d-reconstruction timing`，2026-12-07）。
- 点云：默认导出预算 60 万点上限，实际 32 万；全像素反投影约 283 万点（`recon/rgbd.py::unproject_all`）。

![点云与视锥（14 张）](../../docs/figures/cloud/final_images_vggt_points.png)

*14 张：稠密彩色点云 + 相机视锥。*

![与 COLMAP 对齐叠加](../../docs/figures/pose/final_images_aligned_overlay.png)

*与 COLMAP 稀疏点对齐叠加：绿点 = 距最近 VGGT-Omega 点 < 1% 轨迹跨度，红点 = 更远。*

## 优点 / 局限

**优点**

- 针孔数据上精度远高于其他前馈方案（0.29% vs ZipMap 2.04%），且**输出带 RGB 与置信度**。
- 内参可直接用（+0.25%），无需标定板。
- 一次前向 ~1 s，无需特征匹配、无需 COLMAP。

**局限**

- 只支持**针孔**：鱼眼 / 全景会明显退化（这是 Any3R 存在的理由）。
- 一次前向要求整段图像进显存，长序列需要分块 + 合并（本项目未做）。
- 尺度未知（相似变换），单目序列无法恢复公制尺度。

## 适用场景

针孔相机、帧数在数十张以内、要「快 + 准 + 带颜色的稠密点云」→ 首选。需要公制尺度时挂一段标定尺 / 用 COLMAP 约束。

## 复现

```bash
uv run sota-real-3d-reconstruction evaluate --device cuda          # 生成缓存 + 指标（VGGT-Omega 与 COLMAP）
uv run sota-real-3d-reconstruction timing                          # 纯推理计时
uv run sota-real-3d-reconstruction reconstruct --method vggt --glb auto --screenshot methods/vggt_omega/outputs/vggt.png --no-show
```
