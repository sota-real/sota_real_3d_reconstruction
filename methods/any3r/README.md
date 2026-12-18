# Any3R

> **一句话**：VGGT-Omega 的「任意中心相机」微调版——针孔、鱼眼、全景混在一段里都能重建；在纯针孔数据上精度不如原版，但**相机覆盖范围**是它独有的价值。

| | |
|---|---|
| 论文 | Any3R: Feedforward 3D Reconstruction from Any Camera Type（arXiv [2610.36150](https://arxiv.org/abs/2610.36150)，2026-10）· [PDF](paper/Any3R_2610.36150.pdf) |
| 代码 | <https://github.com/Jingong-Chen/Any3R>（clone 到 `third_party/Any3R`） |
| 权重 | `Jingong/Any3R` 4.58 GB（`/home/hrzn/D/models/pipline_3D/Any3R`，`weights/Any3R` 为软链接） |
| 许可 | 代码 MIT；**权重 FAIR Noncommercial** |
| 输入 | 多视图 RGB + **光线场（内参必需，可 COLMAP 标定或猜 FOV）** |
| 输出 | 位姿 · 沿光线深度 · RGB 点云；**不输出可用内参** |
| 适配器 | `methods/any3r/adapter.py` |

## 方法

把 VGGT 系列的「图像坐标 → 空间方向」假设换成**光线场**：位置编码用每个 patch 的视线方向（角坐标），
损失按像素张开的立体角加权。于是同一套权重可以处理针孔、Brown–Conrady、等距鱼眼、Kannala–Brandt、MEI、
双球、360° 全景等**任意中心相机**，也支持一段里混多种镜头。

与 VGGT-Omega 的关键差别：**内参是输入**（由光线场给出），网络只回归位姿、沿光线的距离与融合点云。

## 两种相机输入

| 模式 | 做法 | 用途 |
|---|---|---|
| `--camera colmap` | 读 `methods/colmap/outputs/colmap_cameras.json`（COLMAP BA 标定，SIMPLE_RADIAL） | 有标定 / 能跑 COLMAP 时的上限 |
| `--camera fov` | 只给一个水平视场角（默认 84°），按针孔生成光线场 | 没有任何标定信息时的零配置启动 |

## 内参是输入还是输出？

**是输入，不是输出。** 这和 VGGT-Omega 有本质区别：

- 官方 README 原话：*"A calibration is needed. Any3R uses the ray field it is given and does not estimate intrinsics."*
- 代码里 `Any3R.forward(images, ray_maps)`：`ray_maps=None` 时会把每一帧按 **360° 全景**读取（等价于「什么都不知道」），而不是去猜针孔内参。
- 它虽然从 VGGT-Omega 继承了 `camera_head`，`pose_enc[:, 7:9]` 仍会输出 `fov_h, fov_w`，但**实测完全不可用**——这个头在 Any3R 的微调里没有被「标定」监督，输出与输入标定几乎无关。

用 `methods/any3r/scripts/probe_any3r_intrinsics.py` 在 14 张、512 长边、画布 352×512 上验证（预测值取自 `pose_enc[:,7:9]` 解码）：

| 相机输入 | 输入 fov_h / fov_w | 预测 fov_h / fov_w | 视场误差 | 结论 |
|---|---|---:|---:|---|
| `colmap`（COLMAP BA 标定） | 63.90° / 84.45° | 39.73° ± 1.01 / 55.61° | **约 −24° / −29°** | 预测头不可用 |
| `fov`（猜 84°） | 63.50° / 84.00° | 39.77° / 55.67° | 约 −24° / −28° | 预测值与输入无关 |

也就是说：**不要试图靠它的 FOV 头拿内参**。要跑它，只有两条路——给真实标定（`--camera colmap`），或按经验猜一个视场（`--camera fov`）。好在本数据上两者位姿精度几乎一样（5.12% vs 5.08%），猜视场足够启动。

```bash
# 复现探针（会写 methods/any3r/outputs/any3r_intrinsics_probe.json；解释器见 docs/local_setup.md）
PYTHONPATH=src ${PYTHON:-.venv/bin/python} methods/any3r/scripts/probe_any3r_intrinsics.py
```

## 实测

| 数据集 | 相机输入 | 中心 RMSE | 旋转均值 | 相邻 RPE 旋转 | 相邻 RPE 方向 | 点云一致性 中位 / p90 | 点数 | 预处理 | forward | 峰值显存 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 14 张 | COLMAP 标定 | 5.12% | 2.39° | 1.68° | 4.75° | 0.15% / 0.53% | 1,955,425 | 5.85 s | **0.77 s** | 7.75 GB |
| 14 张 | 无标定（84°） | 5.08% | 2.43° | 1.72° | 4.68° | 0.15% / 0.53% | 1,955,423 | — | 0.83 s | — |
| 7 张 | COLMAP 标定 | 1.72% | 3.76° | 1.06° | 1.33° | 0.17% / 0.69% | 977,713 | 2.80 s | **0.38 s** | 7.35 GB |
| 7 张 | 无标定（84°） | 1.70% | 3.79° | 1.09° | 1.29° | 0.15% / 0.67% | 977,712 | — | 0.40 s | — |

输入 512 长边，画布 512×352（14 张 517 万像素 → 有效点 196 万，置信度 20% 分位以上）。
forward 取 3 次最小值（14 张：0.77 / 0.80 / 0.81 s）。

![Any3R 点云与视锥（14 张）](../../docs/figures/cloud/final_any3r_images_points_calib.png)

*14 张、COLMAP 标定输入：稠密彩色点云 + 视锥。*

![统一口径点云对比（7 张）](../../docs/figures/cloud/unified_clouds_images_lite.png)

*统一口径对比中的 Any3R（第 3、4 个面板）：结构正确，但整体相对 VGGT-Omega 有可见平移，对应 1.7%~5.1% 的中心误差。*

## 怎么解读这个结果

- **不要**用这张表否定 Any3R：它的训练目标就是「任意镜头」，在**针孔**这一档上让位于专门优化的 VGGT-Omega 是预期行为；
  本数据集没有鱼眼 / 全景，因此它的核心优势无法体现。
- 它的旋转误差（2.39°）与 RPE（1.68°）比中心误差相对更差，说明误差主要来自**姿态**而不是全局尺度；
  在大视场 / 边缘畸变大的图像上这一点会更明显。
- 标定输入的影响很小（5.12% vs 5.08%），说明在 84° 针孔下 `from_fov` 的近似足够好。

## 优点 / 局限

**优点**：唯一支持鱼眼 / 全景 / 混合相机的前馈方案；内参可输入、可猜；输出稠密彩色点云；forward 0.77 s 最快。

**局限**：针孔精度低于 VGGT-Omega；显存峰值 7.75 GB（14 帧 512）；权重是**非商用**许可；
单次前向必须整段进显存。

## 适用场景

现场采集混用广角 / 鱼眼 / 全景（仓储、街景、无人机 + 地面相机混拍）→ 用它。
纯针孔、追求精度 → 用 VGGT-Omega。

## 复现

```bash
# 下载权重
scripts/download_weights.sh any3r

# 标定输入 / 无标定输入
uv run sota-real-3d-reconstruction calibration --export-any3r      # -> methods/colmap/outputs/colmap_cameras.json
uv run sota-real-3d-reconstruction baseline any3r --set all --camera colmap
uv run sota-real-3d-reconstruction baseline any3r --set all --camera fov --hfov 84
```

## 已知问题

- 图像**不做 EXIF 旋转**（与 VGGT-Omega / COLMAP 保持同一像素网格）；样例图 EXIF orientation 均为 1，无影响。
- 内参按针孔标称焦距还原（畸变模型只用 fx/fy/cx/cy），鱼眼数据下 `CameraView.intrinsics` 只用于可视化与指标。
- 深度是**沿光线的距离**，适配器乘以光线 z 分量换成 z 深度后才写入 `CameraView.depth`。
