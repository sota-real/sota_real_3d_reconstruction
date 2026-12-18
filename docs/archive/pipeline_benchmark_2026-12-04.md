# 图像 → 相机位姿 → 点云 → 表面重建：多方案本地实测（2026）

> **历史文档**：写作时项目名为 `recon-lab`，现为 `sota_real_3d_reconstruction`（sota_real 系列 · 3D 重建方向）。
> 文中结论与数字保持原样；复现命令以当前 [README](../../README.md) 与 [AGENTS.md](../../AGENTS.md) 为准。

> 数据：`samples/images`（14 张）与 `samples/images_lite`（7 张）
> 采集设备：DSC 6220×4141 连续帧，工业机房/管廊（弱纹理 + 重复纹理）
> 硬件：Intel i9-14900KF（32 线程）+ RTX 3090 24 GB
> 日期：2026-12-04
> 所有数字均为**本地同数据实测**，未引用任何论文公开指标；耗时**不含模型加载与预热**。

---

## 0. 一页结论

| 流水线环节 | 第一名 | 第二名 | 落地建议 |
|---|---|---|---|
| **相机位姿** | VGGT-Omega（0.29% / 0.40°，14 张） | ZipMap（1.99% / 0.89°，1.52 s forward） | 精度优先用 VGGT-Omega（3090 纯推理 1.18 s）；速度优先用 ZipMap |
| **点云** | ZipMap（254 万点，最密） | VGGT-Omega（32 万点，唯一带 RGB） | 需要稠密彩色底图用 VGGT-Omega；需要高密度几何用 ZipMap |
| **稠密三维重建** | PyMeshLab Screened Poisson | Open3D TSDF | 离线出图用 PyMeshLab；在线/增量用 TSDF |

**统一口径对比**：所有点云已用相机中心 Umeyama 对齐到同一参考系，并统一 z 色带、同一虚拟相机重绘，见 §5。三条轨迹（VGGT-Omega / COLMAP / ZipMap）几乎重合，ABot 明显偏离。

**GPU 结论**：VGGT-Omega 纯推理（forward）在 3090 上 14 张 **1.18 s**、7 张 0.55 s；加上预处理合计 4.22 s。ZipMap / ABot / GLUEMAP 本身即 GPU 方案。COLMAP 在本机只有 CPU。

**推荐组合（本场景）**

1. **精度优先**：VGGT-Omega（GPU）出位姿与彩色点云 → PyMeshLab Screened Poisson 出表面。
2. **吞吐优先**：ZipMap 出位姿与稠密点云（3090 上 1.52 s/14 帧，含预处理 4.64 s）→ PyMeshLab 出表面。
3. **可解释/可标定**：COLMAP 出稀疏结构与重投影质量 → 再用 VGGT-Omega/ZipMap 补稠密。

---

## 1. 实验设置

### 1.1 数据

| 数据集 | 张数 | 分辨率 | 说明 |
|---|---|---|---|
| `images` | 14 | 6220×4141 | DSC_0634–DSC_0647 连续帧 |
| `images_lite` | 7 | 6220×4141 | DSC_0634/0635/0636/0642/0643/0644/0645（抽掉中间 5 帧） |

![输入图像](../figures/data/images_inputs.jpg)

*图 1　14 张输入图像的抽帧预览。*

### 1.2 评估口径

没有激光/标定真值，采用 **14 张 COLMAP 重建作为伪参考**（14/14 注册，平均重投影误差 0.573 px）。所有方法先转换为统一的 `sota_real_3d_reconstruction.types.CameraView` / `ReconstructionResult`，再用同一套 `pose_metrics` 计算：

| 指标 | 定义 | 为什么用它 |
|---|---|---|
| 相机中心 RMSE（% 轨迹跨度） | Umeyama 相似变换对齐参考后，相机中心欧氏误差 / 参考轨迹跨度 | 消除坐标系与尺度差异 |
| 旋转误差均值 | 对齐后光轴夹角 | 与尺度无关 |
| 相邻帧 RPE | 相对旋转 / 基线方向误差 | **对全局相似变换完全不变**，最硬的指标 |
| 点→表面距离 | 点到重建表面的最近距离 / 轨迹跨度 | 衡量表面与观测几何的贴合度 |

> VGGT-Omega 无重投影误差概念；COLMAP 的 0.573 px 只是其内部优化残差，不代表跨方法绝对精度。

### 1.3 计时口径

**主表只计模型推理（forward）时间**，不含模型加载、预热、图像预处理。同时在括号内给出"含预处理"的合计，便于工程估算。

| 环节 | 计时范围 |
|---|---|
| 位姿 / 点云 | `model(images)` 或等价 forward；CUDA 下前后 `torch.cuda.synchronize()`，取 3 次最小值 |
| 预处理 | 读图 + 缩放/裁剪 + 搬到 GPU，单独统计，不计入推理 |
| 表面重建 | 重建算法本身（Poisson/TSDF），不含点云加载 |
| 例外 | ABot 的 `infer` 与 COLMAP、GLUEMAP 是端到端封装，无法拆分内部预处理，表中标注"端到端" |

### 1.4 参与方案

| 环节 | 方案 | 版本 / 权重 | 设备 |
|---|---|---|---|
| 位姿 | VGGT-Omega | 1B / 512 输入，`vggt_omega_1b_512.pt` 4.3 GB | RTX 3090 |
| 位姿 | COLMAP | pycolmap 4.2.1，SIFT 全分辨率 + 全局 BA | CPU（wheel 无 CUDA） |
| 位姿 | ZipMap | `checkpoint_aff_inv.pt` 5.47 GB，518 输入 + TTT | RTX 3090 bf16 |
| 位姿 | GLUEMAP | Pi3 3.83 GB + SALAD 352 MB + VGGSfM tracker + Ceres 2.2 | RTX 3090 |
| 位姿 | ABot-Recon | 魔搭 `amap_cvlab/ABot-Recon` 3.8 GB，12 帧局部窗口 | CPU / RTX 3090 |
| 表面 | Open3D Poisson / TSDF | Open3D 0.20.0 | CPU |
| 表面 | PyMeshLab | MeshLab 2025.7 官方绑定（`pymeshlab 2025.7`） | CPU |
| 表面 | NKSR | NVIDIA 神经核表面重建（本机 wheel 源不可达，见 §4.4） | GPU |

---

## 2. 环节一：相机位姿

### 2.1 总表（14 张 / 7 张，同一批影像）

| 方案 | 设备 | 14 张 中心 RMSE | 14 张 旋转 | 14 张 RPE | 14 张 推理¹ | 7 张 中心 RMSE | 7 张 旋转 | 7 张 RPE | 7 张 推理¹ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **VGGT-Omega** | **RTX 3090** | **0.29%** | **0.40°** | **0.26°** | **1.18 s** | **0.25%** | **0.34°** | 0.16° | **0.55 s** |
| **COLMAP**（参考） | CPU | 0 | 0 | 0 | 13.8 s² | **0.03%** | **0.07°** | **0.02°** | 9.6 s² |
| **ZipMap** | 3090 | 1.99% | 0.89° | 0.50° | **1.52 s** | 0.49% | 0.91° | 0.34° | **0.79 s** |
| **GLUEMAP** | 3090 | 2.66% | 0.84° | 0.70° | 37.4 s³ | 0.47% | 2.01° | 0.27° | 10.7 s³ |
| **ABot-Recon** | 3090 | 29.10% | 71.02° | 16.18° | 5.2 s² | 5.91% | 2.17° | 2.17° | 2.6 s² |

> ¹ 纯 forward，不含加载/预热/预处理。含预处理合计：VGGT-Omega 4.22 s / 2.05 s，ZipMap 4.64 s / 2.41 s。
> ² 端到端封装，无法拆分内部预处理（COLMAP 含 SIFT + 匹配 + BA；ABot 含 12 帧窗口调度）。
> ³ GLUEMAP 为 `--coarse_only` 位姿流水线（含 SIFT、retrieval、全局 BA）；完整 wall 85.1 s。

**VGGT-Omega 的 GPU 前向**：本机 3090 实测预热后 14 帧 forward **1.18 s**、7 帧 0.55 s，与仓库标称的 1.2 s 一致；冷启动首跑 18.3 s 含 CUDA kernel 初始化，已按"不计预热"剔除。

### 2.2 精度细读

- **VGGT-Omega 已达到 COLMAP 量级**：14 张小样本上中心误差 0.29%（约 0.035 个 COLMAP 单位）、旋转 0.40°、相邻帧 RPE 0.26°。7 张抽帧后几乎不退化（0.25% / 0.34°），说明全局注意力在少帧时仍能维持一致的相机几何。
- **ZipMap / GLUEMAP 是"次优但可用"**：14 张中心误差 2.0%–2.7%，旋转 0.84°–0.89°，比 VGGT-Omega 差 5–7 倍中心误差，但仍在同一数量级；7 张时 ZipMap 中心降到 0.49%，GLUEMAP 0.47%，但 GLUEMAP 旋转劣化到 2.01°（少帧时全局旋转约束不足）。
- **ABot 在本段 14 张上失效**：最大相邻帧 RPE 达 174.97°，对应某一帧位姿翻转，随后点云被拉成条带；7 张时恢复到 5.91% / 2.17°，仍明显落后。默认关闭 loop closure 的局部窗口模式不适合长连续段。

### 2.3 速度细读

| 方案 | 14 张 forward | 14 张 含预处理 | 7 张 forward | 7 张 含预处理 | 秒/帧（forward） |
|---|---:|---:|---:|---:|---:|
| **VGGT-Omega（3090）** | **1.18 s** | 4.22 s | **0.55 s** | 2.05 s | **0.08** |
| ZipMap（3090） | 1.52 s | 4.64 s | 0.79 s | 2.41 s | 0.11 |
| ABot（3090） | 5.2 s¹ | — | 2.6 s¹ | — | 0.37 |
| COLMAP（CPU） | 13.8 s¹ | — | 9.6 s¹ | — | 0.99 |
| GLUEMAP（3090） | 37.4 s¹ | — | 10.7 s¹ | — | 2.67 |

> ¹ 端到端封装（含内部预处理 / SIFT / BA），非纯 forward。

- **VGGT-Omega 是纯推理最快的大模型**：GPU forward 14 张 1.18 s、7 张 0.55 s，之前的 18.3 s 是冷启动首跑（含 CUDA kernel 初始化），预热后与仓库标称的 1.2 s 一致。
- ZipMap 的 forward（1.52 s）略慢于 VGGT-Omega，但预处理更重，合计 4.64 s。
- 纯 CPU 下 COLMAP 最快（13.8 s，端到端）。
- GLUEMAP 的时间主要在 SIFT、retrieval 与全局 BA，GPU 加速收益有限。

### 2.4 稳定性（重复运行）

| 方案 | 运行次数 | 结果 |
|---|---|---|
| VGGT-Omega | 2 | 完全确定，两次相机中心差 0.0 |
| COLMAP（7 张） | 5 | 3 次稳定（0.03% / 0.07°），**1 次退化**（34% / 72.6°，1,757 点，Cholesky 失败） |
| ABot | CPU/GPU 各 1 | 精度一致，14 张均漂移 |

> COLMAP 少帧时是"偶发不稳"而非"不稳"，生产上应加注册率 / 最少观测数 / 重投影误差门禁；VGGT-Omega 输出确定，但需置信度过滤。

### 2.5 视觉对比

<table>
<tr>
<td width="50%"><img src="../figures/cloud/final_images_vggt_points.png" width="100%"/></td>
<td width="50%"><img src="../figures/cloud/final_images_colmap_points.png" width="100%"/></td>
</tr>
<tr>
<td align="center">(a) VGGT-Omega：323,806 彩色点 + 14 视锥</td>
<td align="center">(b) COLMAP：3,280 稀疏点 + 14 视锥</td>
</tr>
</table>

*图 2　14 张：VGGT-Omega 墙面/管线/地面连续完整；COLMAP 只保留特征丰富的稀疏点。*

<table>
<tr>
<td width="50%"><img src="../figures/cloud/final_zipmap_images_points_gpu.png" width="100%"/></td>
<td width="50%"><img src="../figures/cloud/final_gluemap_images_points.png" width="100%"/></td>
</tr>
<tr>
<td align="center">(c) ZipMap：2.54M 点，4.8 s</td>
<td align="center">(d) GLUEMAP：24k SIFT 三角化点，37.4 s</td>
</tr>
</table>

*图 3　14 张：ZipMap 墙面最密且连续；GLUEMAP 只有稀疏特征点，但位姿轨迹正确。*

<table>
<tr>
<td width="50%"><img src="../figures/cloud/final_images_lite_vggt_points.png" width="100%"/></td>
<td width="50%"><img src="../figures/cloud/final_abot_images_points.png" width="100%"/></td>
</tr>
<tr>
<td align="center">(e) 7 张 VGGT-Omega：363,419 点</td>
<td align="center">(f) 14 张 ABot：1.23M 点，中段拉丝</td>
</tr>
</table>

*图 4　7 张 VGGT-Omega 与 14 张 ABot 对比。ABot 点数多但 14 张发生整段漂移。*

### 2.6 每个方案的落地推荐

| 方案 | 一句话推荐 |
|---|---|
| **VGGT-Omega** | **精度与稳定性最好、输出确定，适合作为默认位姿与稠密几何方案；必须配 GPU（forward 1.18 s）。** |
| **COLMAP** | **需要可解释的稀疏结构、重投影质量与标定能力时用它；少帧场景要加注册率/观测数门禁，防偶发退化。** |
| **ZipMap** | **追求吞吐（forward 0.11 s/帧）且能接受约 7 倍中心误差时选它，7 张以内精度足够，点云最密。** |
| **GLUEMAP** | **需要"学习前端 + 经典全局 BA"的可控流程时选它，位姿旋转优于 ZipMap，但慢且点云稀疏。** |
| **ABot-Recon** | **目前不要用于长连续段（14 张会漂移）；仅建议在短片段、且带 loop closure 的配置下试用。** |

---

## 3. 环节二：点云

### 3.1 各方案点云产物

| 方案 | 14 张点数 | 7 张点数 | 点/帧（14 张） | RGB | 类型 | 14 张几何稳定性 |
|---|---:|---:|---:|---|---|---|
| **VGGT-Omega** | 323,806 | 363,419 | 23,129 | ✅ | 稠密深度反投影 + 置信度过滤 | 稳定 |
| **ZipMap** | **2,538,200** | 1,269,100 | **181,300** | ❌ | 稠密深度反投影（conf≥0.5） | 稳定 |
| **ABot-Recon** | 1,233,464 | 672,002 | 88,105 | ❌ | 稠密世界点（conf≥0.3） | **漂移/拉丝** |
| **GLUEMAP** | 24,195 | 12,397 | 1,728 | ❌ | SIFT 稀疏三角化 | 稳定但稀疏 |
| **COLMAP** | 3,280 | 2,518 | 234 | ❌ | SIFT 稀疏三角化 | 稳定但稀疏 |

### 3.2 关于 COLMAP 稠密点云（本机不可用的原因）

COLMAP 的稠密点云走 `image_undistorter → patch_match_stereo → stereo_fusion`，其中 **PatchMatch 只有 CUDA 实现**。本机两条路径都不可用：

| 路径 | 检查结果 |
|---|---|
| `pycolmap 4.2.1`（项目 venv） | `pycolmap.has_cuda == False`，`patch_match_stereo` 无法执行 |
| `apt colmap 3.12.6` | 启动横幅明确标注 **"without CUDA"** |

因此本报告点云环节里 COLMAP 只能给出**稀疏**点（3,345 / 2,518 点），这**不代表** COLMAP 的稠密能力。有 CUDA 版 COLMAP 的机器可直接补跑：

```bash
colmap image_undistorter --image_path samples/images --input_path <sparse/0> \
  --output_path colmap_dense --output_type COLMAP
colmap patch_match_stereo --workspace_path colmap_dense --workspace_format COLMAP \
  --PatchMatchStereo.geom_consistency true
colmap stereo_fusion --workspace_path colmap_dense --workspace_format COLMAP \
  --input_type geometric --output_path colmap_dense/fused.ply
```

预期特点：稠密点数量级与 VGGT-Omega/ZipMap 相当（百万级），但耗时在分钟级（24 张 6220×4141 全分辨率），且对弱纹理墙面依赖人工/几何一致性约束。

### 3.3 一致性（以 COLMAP 稀疏点为探针，14 张）

| 指标 | VGGT-Omega | 说明 |
|---|---:|---|
| 稀疏点→VGGT-Omega 点云 中位距离 | **0.40%** | 约 0.048 个 COLMAP 单位 |
| 稀疏点→VGGT-Omega 点云 p90 | 1.98% | 主要来自弱纹理处 COLMAP 离群点与 VGGT-Omega 边缘平滑 |
| 1% 阈值内占比 | **81.0%** | |
| 2% 阈值内占比 | 90.0% | |

> 7 张子集的参考点包含被抽掉视角才可见的区域，p90 与内点比例受覆盖范围影响，中位距离更能反映几何一致性。

### 3.4 每个方案的落地推荐

| 方案 | 一句话推荐 |
|---|---|
| **VGGT-Omega** | **唯一带 RGB 的稠密点云（32 万点），可直接做彩色表面/贴图，均衡性最好。** |
| **ZipMap** | **需要高密度几何（254 万点）时用它，但无颜色，需从图像投影回填。** |
| **ABot** | **点数虽多，但 14 张漂移，点云不可直接使用；仅在短片段验证。** |
| **GLUEMAP / COLMAP** | **只当"稀疏控制点/质量探针"，不要当稠密底图。** |

---

## 4. 环节三：稠密三维重建（表面）

### 4.1 方案与管线

| 方案 | 版本 | 去噪 | 重建 | 特点 |
|---|---|---|---|---|
| Open3D Poisson（原） | 0.20 | 无 | Poisson + 密度分位裁剪 | 快，但相邻结构易糊连 |
| Open3D TSDF（legacy） | 0.20 | 深度置信度过滤 | 均匀 TSDF + Marching Cubes | 不虚构未观测区，增量友好 |
| **PyMeshLab（采用）** | **MeshLab 2025.7** | **统计离群点 + 法向估计** | **Screened Poisson（Kazhdan）** | **细节最好，CPU 可跑** |
| Open3D VoxelBlockGrid | 0.20 Tensor API | 深度置信度过滤 | 稀疏块 TSDF + MC | 新版实现，内存/速度更优 |
| NKSR | NVIDIA 神经核 | 神经隐式 | 需 torch 2.0 + cu118 | 见 §4.4 |

PyMeshLab 管线（`methods/meshlab/adapter.py::mlab_poisson`）：

```
统计离群点去除（k=32，阈值 0.8）
  → 法向估计（k=16，朝向相机）
  → Screened Poisson（depth=10, samplespernode=2, pointweight=6, scale=1.05）
  → 按"到点云距离"裁剪 Poisson 封口外壳
  → 顶点色回填
```

### 4.2 管道区域指标（DSC_0636，ROI 223,831 点）

| 指标 | Open3D Poisson | Open3D TSDF | PyMeshLab | Open3D VBGL |
|---|---|---|---|---|
| 输入点 | 223,831 | 223,831 | 220,876 | 223,831 |
| 顶点 / 面 | 90,227 / 179,999 | 114,146 / 205,043 | 380,188 / 762,578 | 117,548 / 221,679 |
| 点→表面 中位 | 0.03% | 0.04% | **0.01%** | 0.05% |
| 点→表面 p90 | **0.09%** | **0.09%** | **0.07%** | 0.36% |
| CPU 耗时 | ≈4 s | 0.3 s | 104 s | **4.2 s** |
| 未观测区 | 糊连 | 留白 | 裁剪后留白 | 留白 |

### 4.3 视觉对比

![管道特写](../figures/surface/pipes_hero_compare.png)

*图 5　管道特写（DSC_0636）：左原图 / 中 Open3D Poisson / 右 PyMeshLab。旧方案把四根管与支架糊成一片，绿色标签与砖缝丢失；PyMeshLab 管身、阀体、支管、砖缝均保留。*

![照片视角五列对比](../figures/surface/pipes_view_compare.png)

*图 6　照片视角五列：原图 / 点云 / Open3D Poisson / TSDF / PyMeshLab。*

![斜视近景](../figures/surface/pipes_closeup_compare.png)

*图 7　斜视虚拟相机：TSDF 在未观测区留白，PyMeshLab 保留观测表面并去掉封口外壳。*

![全场景 lite](../figures/surface/mlab_images_lite_full.png)

*图 8　7 张全场景 PyMeshLab 表面（350k 面 / 7.0 MB，点→表面中位 0.02%）。顶部管廊被裁成若干片，是单侧观测 + 封口裁剪的必然结果。*

### 4.4 2026 新方案测试

为确认"新版本 API / 新算法是否真的更好"，在同一 ROI 上补跑了两个 2026 可用的新方案：

**（a）Open3D 0.20 `VoxelBlockGrid`（Tensor 版稀疏 TSDF）**

Open3D 0.20（2026-09）把 TSDF 迁移到 Tensor API，用稀疏 voxel block 存储，内存随观测区域增长而不是整个包围盒：

```python
vbg = o3d.t.geometry.VoxelBlockGrid(
    attr_names=("tsdf", "weight", "color"),
    attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
    attr_channels=((1,), (1,), (3,)), voxel_size=0.004,
    block_resolution=16, block_count=100_000)
```

| 项目 | legacy UniformTSDF | VoxelBlockGrid |
|---|---|---|
| 顶点 / 面 | 114,146 / 205,043 | 117,548 / 221,679 |
| 点→表面 中位 / p90 | 0.04% / 0.09% | 0.05% / 0.36% |
| 耗时 | 0.3 s | 4.2 s |
| 内存 | 固定立方体，随场景立方增长 | 只分配观测到的块 |

结论：几何与 legacy TSDF 等价，优势在大场景内存；本场景太小，反而因为块分配更慢。

**（b）已弃用：MeshLab 2025.7 RIMLS**

同期也测了 RIMLS（隐式 MLS + Marching Cubes，6.7 s / 146,014 顶点），点→表面中位 0.04% 看似不差，但 p90 达 **1.08%**，表面破碎、大量悬空小面，近景完全不可用。**结论：弃用**，仅保留在下图中作为对照。

![新方案对比](../figures/surface/new_surface_compare.png)

*图 9　左：原照片；中：Open3D 0.20 VoxelBlockGrid（可用）；右：MeshLab 2025.7 RIMLS（已弃用，破碎）。*

**（c）NKSR（NVIDIA 神经核表面重建）**

NKSR 的预编译 wheel 只提供 `torch 2.0.0+cu118`，与本项目主环境（torch 2.15 + cu132）ABI 不兼容，需要独立 Python 3.10 环境（搭建步骤见 [baselines.md](../baselines.md#nksr)）：

```bash
# 独立环境 .venv-nksr 内运行（不走 sota-real-3d-reconstruction 入口）
PYTHONPATH=src .venv-nksr/bin/python methods/nksr/scripts/run_nksr.py --set images_lite
```

<!-- NKSR_RESULT -->
**本机状态：未跑通（依赖源不可达）**

- 独立环境已建好：Python 3.10 + `torch 2.0.0+cu118`（3.9 GB，`torch.cuda.is_available() == True`）。
- 但 `nksr` 只发布在 `nksr.s3.ap-northeast-1.amazonaws.com`（PyPI 无此包），本机访问该 S3 超时，wheel 无法下载。
- 因此本轮没有 NKSR 数字。内网/公网可达该 S3 的机器可直接执行：

```bash
PYTHONPATH=src .venv-nksr/bin/python methods/nksr/scripts/run_nksr.py --set images_lite
PYTHONPATH=src .venv-nksr/bin/python methods/nksr/scripts/run_nksr.py --set images
```

**替代的 2026 大模型路线**（如需在本机继续加测，按可行性排序）：

| 候选 | 类型 | 权重来源 | 本机状态 |
|---|---|---|---|
| VGGT-Omega 1B | 前馈位姿+点云（2026） | 已有本地权重 | ✅ 已实测（本报告主力） |
| **Depth Anything 3 (DA3-LARGE)** | 前馈位姿+深度（2025-11） | `depth-anything/DA3-LARGE` 1.64 GB | ⏳ 环境与脚本就绪，权重下载受限 |
| MapAnything | VGGT-Omega 系多任务重建（2025） | HF | 未尝试 |
| NKSR / NoKSR | 神经表面重建 | S3 / GitHub | 本轮受网络限制 |

**DA3 本机状态**：独立环境已建好（复用主环境 torch 2.15，`depth_anything_3` 可导入），适配器 `methods/da3/adapter.py` 已写好（环境见 [baselines.md](../baselines.md#da3)）。唯一卡点是 1.64 GB 权重：hf-mirror 单连接实测约 1 MB/分钟，ModelScope 无该模型镜像。权重到位后一条命令即可补测：

```bash
scripts/download_weights.sh da3                      # 或手动放到 weights/da3-large
PYTHONPATH=src .venv-da3/bin/python -m sota_real_3d_reconstruction.cli.main baseline da3
```

### 4.5 每个方案的落地推荐

| 方案 | 一句话推荐 |
|---|---|
| **PyMeshLab** | **离线出图首选：管道/阀门细节最完整、贴合点云（中位 0.01%），CPU 即可，无需权重。** |
| **Open3D TSDF（legacy）** | **需要增量/在线重建、或不能虚构未观测区域时用它，0.3 s 级别且结构忠实。** |
| **Open3D VoxelBlockGrid** | **大场景要控内存时换它；小场景收益不明显。** |
| **Open3D Poisson** | **仅在只求快速预览时使用；有细长结构（管道、栏杆）时不建议。** |
| **NKSR** | **需要神经隐式、且能接受固定 torch 版本与 GPU 依赖时使用；见 §4.4(c)。** |

---

## 5. 统一视觉对比

前面的截图来自各方案自己的可视化脚本，坐标系、配色、相机角度都不同，无法直接对比。本节统一口径：

1. 所有点云用**相机中心做 Umeyama 对齐**到 14 张 COLMAP 参考系；
2. 所有点云用**同一 z 范围**（参考点云的 2%–98% 分位）做 turbo 高度着色；
3. 所有面板用**同一个虚拟相机**（参考第一帧同向，绕 up 轴转 30°）；
4. 统一白底、统一点大小。

**点云（14 张 / 7 张）**

![统一口径点云 14 张](../figures/cloud/unified_clouds_images.png)

*图 10　14 张，统一视角与配色：VGGT-Omega（32 万）/ COLMAP 稀疏（3,345）/ ZipMap（254 万）/ ABot（123 万）。前三者几何与色带分布高度一致；ABot 因漂移在对齐后塌缩成一小团。*

![统一口径点云 7 张](../figures/cloud/unified_clouds_images_lite.png)

*图 11　7 张同口径对比。7 张时 ABot 明显恢复，但仍小于其余方案。*

**相机位姿轨迹**

![统一口径位姿 14 张](../figures/pose/unified_poses_images.png)

*图 12　14 张相机轨迹（红色）与相机中心。VGGT-Omega / COLMAP / ZipMap 三条轨迹几乎完全重合；ABot 轨迹形状与尺度都明显偏离，与其 29.10% 的 RMSE 一致。*

![统一口径位姿 7 张](../figures/pose/unified_poses_images_lite.png)

*图 13　7 张相机轨迹。ABot 已接近参考形状，但仍有可见偏移。*

> 说明：GLUEMAP 的 `coarse_triangulated` 中间产物已被后续运行覆盖，本轮未能导出点云参与统一渲染；其位姿指标仍见 §2。

## 6. 端到端组合推荐

| 场景 | 位姿 | 点云 | 表面 | 理由 |
|---|---|---|---|---|
| **离线高精度出图**（本报告） | VGGT-Omega | VGGT-Omega 彩色点云 | PyMeshLab | 精度最高 + 唯一带色 + 细节最好 |
| **批量/在线重建** | ZipMap | ZipMap 稠密点 | Open3D TSDF | forward 0.11 s/帧，增量友好 |
| **可解释 / 可标定交付** | COLMAP | COLMAP 稀疏 | 第三方 MVS | 重投影误差可审计 |
| **研究对照 / 新方法基线** | GLUEMAP | SIFT 三角化 | NKSR | 学习前端 + 经典 BA，神经表面 |

---

## 7. 复现命令

以下命令均在项目根目录执行，入口统一为 ``sota-real-3d-reconstruction``（安装见 [README](../../README.md)，第三方源码 / 权重见 [baselines.md](../baselines.md)）。

```bash
export SOTA_REAL_3D_RECONSTRUCTION_WEIGHTS=<权重目录>  # scripts/download_weights.sh 的输出目录

# 0) 位姿 + 点云：VGGT-Omega（GPU）与 COLMAP（CPU）→ 重建缓存 + 指标（§2.1 的 VGGT-Omega / COLMAP 行）
uv run sota-real-3d-reconstruction evaluate --device cuda --json outputs/metrics.json

# 0b) 纯推理计时（§2.3；不含加载 / 预热 / 预处理，取 3 次最小值）
uv run sota-real-3d-reconstruction timing

# 0c) 单独重建 + Open3D 截图 + GLB
uv run sota-real-3d-reconstruction reconstruct --method both --glb auto --screenshot outputs/overview.png --no-show

# 1) ZipMap（源码与权重见 baselines.md）
uv run sota-real-3d-reconstruction baseline zipmap --set all --device cuda

# 2) ABot-Recon
uv run sota-real-3d-reconstruction baseline abot --set all --device cuda

# 3) GLUEMAP：在其独立环境里跑出 COLMAP 稀疏模型后，只做评估（--wall 为手工记录的端到端耗时）
uv run sota-real-3d-reconstruction baseline gluemap --sparse <gluemap 输出 sparse/0> --set images --wall 37.4

# 4) 表面：管道 ROI 近景对比（§4.2–4.3；PyMeshLab 采用参数）
uv run sota-real-3d-reconstruction surface roi --set images_lite --methods tsdf,poisson,meshlab --hero \
  --mlab-depth 10 --mlab-spn 2 --mlab-pw 6 --mlab-scale 1.05 --mlab-trim 0.08
# 4b) 2026 新方案对照：VoxelBlockGrid 与 RIMLS（已弃用）
uv run sota-real-3d-reconstruction surface roi --set images_lite --methods vbgl,rimls --tag new_surface
# 4c) 全场景 PyMeshLab（图 8）
uv run sota-real-3d-reconstruction surface full --sets images_lite,images --methods meshlab --mlab-trim 0.008

# 5) 表面：NKSR（独立环境，本机未跑通）
PYTHONPATH=src .venv-nksr/bin/python methods/nksr/scripts/run_nksr.py --set images_lite

# 6) 统一视觉对比（§5：同对齐、同配色、同虚拟相机）
uv run sota-real-3d-reconstruction compare

# 7) 旧版报告截图（legacy_report.md）
uv run sota-real-3d-reconstruction report-assets

# 8) COLMAP 稠密（需 CUDA 版 colmap，本机 wheel 无 CUDA）
colmap image_undistorter --image_path samples/images --input_path <sparse/0> \
  --output_path colmap_dense --output_type COLMAP
colmap patch_match_stereo --workspace_path colmap_dense --workspace_format COLMAP \
  --PatchMatchStereo.geom_consistency true
colmap stereo_fusion --workspace_path colmap_dense --workspace_format COLMAP \
  --input_type geometric --output_path colmap_dense/fused.ply
```

---

## 附录 A　指标定义

| 指标 | 计算方式 | 取值范围 |
|---|---|---|
| 相机中心 RMSE | Umeyama 对齐后 ‖t̂ − t‖ / 参考轨迹跨度 | 越小越好 |
| 旋转误差 | 对齐后光轴夹角（度） | 越小越好 |
| 相邻帧 RPE | 相邻帧相对旋转/基线方向误差 | 越小越好，对相似变换不变 |
| 点→表面距离 | 点到网格最近距离 / 轨迹跨度 | 越小越好 |

实现见 `src/sota_real_3d_reconstruction/metrics/pose.py`、`metrics/surface.py`；指标定义的单元测试见 `tests/test_metrics.py`。

## 附录 B　原始数据

各方案的完整指标（JSON）现分布在 `methods/<name>/results/`，共享汇总仍留在 [`docs/metrics/raw/`](../metrics/raw/)：

- `methods/abot/results/abot_metrics_gpu.json` / `abot_metrics_cpu.json`（ABot）
- `methods/zipmap/results/zipmap_metrics_images_gpu.json`（ZipMap）
- `methods/gluemap/results/gluemap_metrics_images.json` / `gluemap_metrics_images_lite.json`（GLUEMAP）
- `docs/metrics/raw/metrics.json` / `analysis.json` / `final_metrics.json`（VGGT-Omega vs COLMAP）
- `docs/metrics/raw/new_surface_metrics.json`（VoxelBlockGrid / RIMLS）

VGGT-Omega / COLMAP 的统一 `ReconstructionResult` 缓存为 `outputs/cache/recon_cache.pkl`，由 `sota-real-3d-reconstruction evaluate` 生成（不入库）。

旧版完整报告（含逐项推导与更多截图）：[legacy_report.md](vggt_vs_colmap_report_2026-12-03.md)
