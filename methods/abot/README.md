# ABot-Recon

> **一句话**：12 帧局部窗口的前馈重建；7 张可用（5.91%），**14 张连续段会整段漂移（29.10% / 71°）**——长序列必须开 loop closure。

| | |
|---|---|
| 论文 | Revisiting Local Context for Long-Horizon Streaming 3D Reconstruction（技术报告，2026）· [PDF](paper/ABot-Recon_TechReport.pdf) |
| 代码 | <https://github.com/amap-cvlab/ABot-Recon>（clone 到 `third_party/abot-recon`） |
| 权重 | ModelScope `amap_cvlab/ABot-Recon`（`abot_recon.safetensors` 3.8 GB） |
| 适配器 | `src/sota_real_3d_reconstruction/baselines/abot.py` |
| 输入 | 多视图 RGB；不需要内参 / 位姿 |
| 输出 | 位姿 · 点云（无 RGB）；**不输出内参** |

## 方法

把长序列切成 12 帧的**局部窗口**，每个窗口内做前馈重建（窗口内位姿 + 世界点），窗口之间用重叠帧对齐；
可选 loop closure 修正累积漂移。本适配器默认 `loop_closure=False`（与上游 demo 一致），
`AbotRecon.infer` 是端到端封装（含窗口调度与预处理）。

## 实测

| 数据集 | loop closure | 中心 RMSE | 旋转均值 | 相邻 RPE 旋转 | 相邻 RPE 方向 | 点云一致性 中位 / p90 | 点数 | 端到端 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 14 张 | 关 | 29.10% | 71.02° | 16.18° | 68.90° | 6.24% / 10.51% | 1,233,464 | 4.7 s |
| 7 张 | 关 | **5.91%** | 2.17° | 2.17° | 4.16° | 0.22% / 1.17% | 672,002 | 2.5 s |

两次重复运行结果一致（29.10% / 5.91%），说明这是稳定行为而不是随机失败。

![ABot 点云与视锥（14 张）](../../../figures/cloud/final_abot_images_points.png)

*14 张：关掉 loop closure 后整段漂移，对齐到参考坐标系后点云塌缩成一团。*

## 优点 / 局限

**优点**：速度快（14 张 4.7 s）、显存友好（窗口制）、输出稠密世界点；12 帧窗口内的相对几何是可靠的。

**局限**

- 长序列整段漂移：本数据的 14 张正好跨越两个以上窗口，累积误差放大到 29%（71°）。
- 不输出内参（内部近似），视锥只能按 `f = 0.9·W` 画，标定环节无法评估。
- 无 RGB 输出（按深度着色）。

## 适用场景

短视频 / 小场景（≤12 帧、单窗口）可以；长序列必须先开 loop closure 并用 COLMAP 之类做一次全局校正。

## 复现

```bash
git clone --depth 1 https://github.com/amap-cvlab/ABot-Recon.git third_party/abot-recon
SOTA_REAL_3D_RECONSTRUCTION_ABOT_RECON_DIR=$PWD/third_party/abot-recon \
  uv run sota-real-3d-reconstruction baseline abot --set all --device cuda --tag gpu
```

## 已知问题

- ModelScope 的权重目录里**只有** `abot_recon.safetensors` + 配置，没有 Python 包；包需从 GitHub clone。
- `model.infer` 是端到端封装（含窗口调度与预处理），与纯 forward 计时不可直接比。
- 开 `--loop-closure` 会显著变慢，本项目未测（留待补）。
