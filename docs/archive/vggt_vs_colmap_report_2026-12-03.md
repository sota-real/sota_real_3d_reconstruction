# VGGT-Omega vs COLMAP 三维重建对比报告

> **历史文档**：写作时项目名为 `recon-lab`，现为 `sota_real_3d_reconstruction`（sota_real 系列 · 3D 重建方向）。
> 文中结论与数字保持原样；复现命令以当前 [README](../../README.md) 与 [AGENTS.md](../../AGENTS.md) 为准。

> **本文是早期版本（2026-12-03）的完整报告**，保留了逐项推导与更多截图；其中 VGGT-Omega 的 CPU 耗时、以及 "VGGT GPU 前向为仓库读数" 的说法已被后续本地实测取代。
> **最新结论与计时口径以 [report.md](pipeline_benchmark_2026-12-04.md) 为准**；本文的复现命令对应的新入口见 [report.md §7](pipeline_benchmark_2026-12-04.md#7-复现命令)。

> 数据：`samples/images`（14 张）与 `samples/images_lite`（7 张）
> 日期：2026-12-03　|　硬件：Intel i9-14900KF（32 线程）+ RTX 3090 24 GB
> 结论口径：本地实测；VGGT/COLMAP 为 CPU，ABot-Recon / ZipMap / GLUEMAP 在同一批 14/7 张影像上本地运行，CPU/GPU 与"是否含模型加载"分别标注。

---

## 1. 结论摘要

| 维度 | 结论 |
|---|---|
| **位姿精度** | 14 张上 VGGT 与 COLMAP 高度一致：相机中心 RMSE **0.29%**（轨迹跨度），旋转误差均值 **0.40°**，相邻帧 RPE 仅 **0.26°**。7 张子集上 VGGT 为 0.25% / 0.34°，几乎没有退化。 |
| **稠密几何** | VGGT 直接输出 32–36 万带色点云与 416×624 深度图，Poisson 约 2 s 出 9–10 万顶点网格；COLMAP 输出 2.5–3.3 千稀疏点，稠密化需额外 MVS。 |
| **效率（CPU）** | 14 张：VGGT 68.2 s vs COLMAP 13.8 s；7 张：32.3 s vs 9.6 s。VGGT 含约 8.1 s 固定模型加载，单图推理约 3.5–4.3 s。 |
| **效率（GPU）** | 仓库在 RTX 3090 上实测 14 帧冷启动约 15.1 s、预热后前向约 **1.2 s**（本次因 3090 被 vLLM 占用 19 GB 未复测）。GPU 可用时 VGGT 端到端显著快于 COLMAP。 |
| **内存** | VGGT 峰值 9.4–10.8 GB；COLMAP 峰值 17.1–18.8 GB（全分辨率 SIFT 与 BA 主导）。 |
| **小样本稳定性** | VGGT 完全确定性（两次运行相机中心差 0.0）；COLMAP 在 7 张上 5 次运行中有 **1 次初始化退化**（1,757 点、位姿漂移 34%），其余 3 次稳定在 0.03% / 0.07°。 |
| **2026 方案本地实测** | ZipMap：14 张 **0.89° / 1.99%**、4.8 s，7 张 **0.91° / 0.49%**、2.5 s；GLUEMAP：14 张 **0.84° / 2.66%**、37.4 s，7 张 **2.01° / 0.47%**、10.7 s；ABot：7 张 2.13° / 6.07°，14 张漂移。全部同数据本地运行（详见 5.4–5.7）。 |
| **总体判断** | 本场景下 **VGGT-Omega 的位姿精度已达到 COLMAP 水平**，且稠密输出一步到位；COLMAP 的优势在于可解释的稀疏测量、重投影误差与成熟的大场景/标定能力。 |

---

## 2. 测试设置

### 2.1 数据

| 数据集 | 张数 | 分辨率 | 说明 |
|---|---|---|---|
| `images` | 14 | 6220×4141 | DSC_0634–DSC_0647 连续帧 |
| `images_lite` | 7 | 6220×4141 | DSC_0634/0635/0636/0642/0643/0644/0645，抽掉中间 5 帧 |

场景为工业机房/管廊：大面积重复纹理金属墙面、橙色饰板、管线与支架，属于 **纹理较弱且重复** 的困难场景。

![输入图像（14 张）](../figures/data/images_inputs.jpg)

*图 1　14 张输入图像的抽帧预览。*

### 2.2 软件与参数

| 项目 | 配置 |
|---|---|
| VGGT-Omega | 1B 参数，512 输入，权重 `vggt_omega_1b_512.pt`（约 4.3 GB），PyTorch 2.15.0 / Python 3.12 |
| VGGT 深度 | 416×624，点云按置信度与预算筛选，单组约 30–36 万点 |
| COLMAP | pycolmap 4.2.1，SIFT 全分辨率，穷举匹配，增量式 Mapping + 全局 BA |
| ABot-Recon | 魔搭 `amap_cvlab/ABot-Recon`（3.8 GB），504×280，12 帧局部窗口；CPU float32 / GPU bf16 |
| ZipMap | 官方 `checkpoint_aff_inv.pt`（5.47 GB），518×518，bf16，depth_conf≥0.5 |
| GLUEMAP | Pi3（3.83 GB）+ SALAD + VGGSfM tracker + Ceres 2.2 全局 BA，`skip_doppelgangers` |
| 后处理 | Open3D 0.20.0；PyMeshLab 2025.7（MeshLab 官方绑定）；Poisson 深度 9（Open3D）/ 10（PyMeshLab） |

### 2.3 评估口径

由于没有激光/标定真值，采用 **以 14 张 COLMAP 重建作为伪参考**（14/14 注册，平均重投影误差 0.573 px）。所有方法（VGGT / COLMAP / ABot / ZipMap / GLUEMAP）都先转换为统一的 `scene_reconstruction.CameraView` / `ReconstructionResult`，再用同一套 `pose_metrics` 统计，避免不同工具坐标系/尺度带来的偏差：

1. **位姿一致性**：用 Umeyama 相似变换把待评方法对齐到参考（消除尺度/坐标系差异），统计相机中心 RMSE（按参考轨迹跨度归一化）与光轴旋转角误差。
2. **相对位姿误差 RPE**：对相邻帧计算相对旋转与基线方向误差，**对全局相似变换完全不变**，是与尺度无关的硬指标。
3. **点云一致性**：以参考 COLMAP 稀疏点为探针，计算其到待评方法点云的最近邻距离，按轨迹跨度归一化；同时统计 1%/2% 阈值内比例。
4. VGGT 无重投影误差概念，COLMAP 的重投影误差仅作为其内部优化质量参考，不作为跨方法绝对精度。

> 说明：7 张子集的点云统计中，参考稀疏点包含 14 张视角才覆盖的区域，p90 会混入"未覆盖"而非"重建错误"，因此以中位数和 1% 内比例为主。

---

## 3. 效率对比

| 指标 | VGGT 14 张 | COLMAP 14 张 | VGGT 7 张 | COLMAP 7 张 |
|---|---:|---:|---:|---:|
| 端到端耗时（CPU） | 68.2 s | 13.8 s | 32.3 s | 9.6 s |
| 固定模型加载 | ≈8.1 s | — | ≈8.1 s | — |
| 单图平均推理 | ≈4.3 s | ≈1.0 s | ≈3.5 s | ≈1.4 s |
| 峰值 RSS | 9.4 GB | 17.1 GB | 10.8 GB | 18.8 GB |
| 输出点云 | 323,806 | 3,280 | 363,419 | 2,518 |
| 点/图 | 23,129 | 234 | 51,917 | 360 |
| 稠密深度 | 14×416×624 | 无 | 7×416×624 | 无 |
| GPU 预热前向 | ≈1.2 s（README） | —（CPU SIFT） | ≈1.2 s（README） | —（CPU SIFT） |

**解读：**

- **纯 CPU 下 COLMAP 更快**：14 张约 1 s/图，VGGT 约 4.3 s/图。VGGT 的时间主要花在 1B Transformer 的全局注意力与 CPU 矩阵运算上，模型加载 8.1 s 是固定开销。
- **GPU 可用时结论反转**：仓库在 3090 上 14 帧预热后前向仅 1.2 s，加上预处理仍远快于 COLMAP 的 13.8 s。本次 3090 被 vLLM 占用 19 GB，VGGT 只能走 CPU，故效率表不代表 VGGT 的最佳形态。
- **内存**：COLMAP 在 6220×4141 全分辨率上提取 SIFT 并做 BA，峰值 17–19 GB；VGGT 峰值 9–11 GB。若机器内存紧张，VGGT 更友好。
- **点数差异近两个数量级**：VGGT 一次前馈得到稠密点云，COLMAP 得到的是稀疏特征三角化结果，两者不是同一层级的产品；COLMAP 要得到稠密点还需额外 MVS 步骤（本次未运行）。
- **VGGT 点数不随帧数单调增长**：其点云受全局点预算与置信度过滤控制，7 张时每帧采样更密（51,917 点/帧，14 张为 23,129 点/帧），因此总点数反而更多，但这不代表精度更高。

---

## 4. 精度对比

### 4.1 汇总表（以 14 张 COLMAP 为参考）

| 指标 | VGGT 14 张 | COLMAP 14 张（参考） | VGGT 7 张 | COLMAP 7 张 |
|---|---:|---:|---:|---:|
| 注册帧 | 14/14 | 14/14 | 7/7 | 7/7 |
| 相机中心 RMSE（% 轨迹跨度） | **0.29%** | 0（参考） | **0.25%** | **0.03%** |
| 中心误差最大值 | 0.50% | 0 | 0.35% | 0.05% |
| 旋转误差均值 | **0.40°** | 0 | **0.34°** | **0.07°** |
| 旋转误差最大值 | 0.60° | 0 | 0.42° | 0.09° |
| 相邻帧 RPE-旋转（均值） | **0.26°** | 0 | **0.16°** | **0.02°** |
| 相邻帧 RPE-方向（均值） | **0.62°** | 0 | **0.56°** | **0.05°** |
| COLMAP 官方重投影误差 | 无此概念 | 0.573 px | 无此概念 | 0.520 px |
| 稀疏点→点云中位距离 | **0.40%** | 0 | **0.47%** | **0.15%** |
| 稀疏点→点云 p90 | 1.98% | 0 | 5.95%¹ | 33.75%¹ |
| 1% 阈值内点数占比 | **81.0%** | 100% | **70.5%**¹ | **78.2%**¹ |
| 2% 阈值内点数占比 | 90.0% | 100% | 85.3%¹ | 80.0%¹ |

> ¹ 7 张子集的参考点包含被抽掉视角才可见的区域，p90 与内点比例受 **覆盖范围** 影响，中位距离更能反映几何一致性。

### 4.2 怎么读这些数字

- **0.29% / 0.40° 的中心与旋转一致性非常高**。参考轨迹跨度约 12 个 COLMAP 单位，0.29% 约为 0.035 个单位；相邻帧 RPE 0.26° 意味着 VGGT 的相对运动与 COLMAP 几乎重合。对 14 张有重叠的连续帧，这说明 VGGT-Omega 在本场景的相机估计已经达到传统 SfM 的精度量级。
- **点云中位距离 0.40%**（约 0.048 个单位）同样说明 VGGT 的稠密表面与 COLMAP 稀疏三角化点一致。p90 升到 1.98%，主要来自 COLMAP 在弱纹理/重复纹理处的少量离群点，以及 VGGT 深度在物体边缘的平滑。
- **7 张时 VGGT 几乎不退化**（0.25% / 0.34°），说明其全局注意力在少帧时仍能维持一致的相机几何；COLMAP 在 3 次稳定运行中甚至更准（0.03% / 0.07°），但存在偶发退化（见 4.3）。
- **COLMAP 的 0.52–0.57 px 是其内部重投影残差**，优化目标就是它，因此数值小并不等于绝对精度高；VGGT 没有该指标，需依赖跨方法一致性来验证。

### 4.3 重复运行稳定性（7 张，5 次）

| 运行 | 注册帧 | 点数 | 重投影误差 | 相对参考中心 RMSE | 相对参考旋转 |
|---|---:|---:|---:|---:|---:|
| COLMAP 稳定运行 ×3 | 7/7 | 2,510–2,523 | 0.504–0.520 px | **0.03%** | **0.06–0.10°** |
| COLMAP 退化运行 ×1 | 7/7 | 1,757 | 0.460 px | **34.0%** | **72.6°** |
| VGGT ×2 | 7/7 | 363,419 | — | **0.25%** | **0.34°** |

- COLMAP 退化那次日志中出现多次 `Linear solver failure ... dense Cholesky factorization`，且最少观测帧仅 34 个点（稳定运行约 415 个），属于少帧 + 弱连接下的 **地图初始化/BA 局部极小**。
- VGGT 两次运行的相机中心最大差异为 **0.0**，输出完全确定。对自动化流水线而言，"可重复"本身是重要优势。
- 结论：**COLMAP 少帧时并非不稳，而是偶发不稳**，生产上应加入注册率、最少观测数、重投影误差等门禁；VGGT 则需依赖置信度过滤与多视角一致性检查。

---

## 5. 视觉对比

> 截图说明：点云已按相机距离的 90/95 分位裁剪极端离群点，仅用于可视化；视锥体颜色对应不同相机。

### 5.1 全量 14 张

<table>
<tr>
<td width="50%"><img src="../figures/cloud/final_images_vggt_points.png" width="100%"/></td>
<td width="50%"><img src="../figures/cloud/final_images_colmap_points.png" width="100%"/></td>
</tr>
<tr>
<td align="center">(a) VGGT-Omega：323,806 个带色稠密点 + 14 个相机视锥</td>
<td align="center">(b) COLMAP：3,280 个稀疏三角化点 + 14 个相机视锥</td>
</tr>
</table>

*图 2　全量 14 张的点云与相机轨迹。VGGT 墙面、管线、地面连续完整；COLMAP 仅保留特征丰富的稀疏点，大面积弱纹理区域缺失。*

<table>
<tr>
<td width="50%"><img src="../figures/surface/final_images_vggt_surface.png" width="100%"/></td>
<td width="50%"><img src="../figures/pose/final_images_aligned_overlay.png" width="100%"/></td>
</tr>
<tr>
<td align="center">(c) VGGT 点云 Poisson 表面（92,784 顶点 / 185,083 面）</td>
<td align="center">(d) 对齐叠加：蓝灰=VGGT，绿=COLMAP 点误差&lt;1%，红=≥1%</td>
</tr>
</table>

*图 3　稠密表面与一致性叠加。表面在墙面和管线处连续，边界/遮挡处可见轻微拉丝；叠加图中绝大多数绿点落在 VGGT 表面上，红色主要集中在视野边缘与弱纹理/离群区域。*

### 5.2 7 张 lite 子集

<table>
<tr>
<td width="50%"><img src="../figures/cloud/final_images_lite_vggt_points.png" width="100%"/></td>
<td width="50%"><img src="../figures/cloud/final_images_lite_colmap_points.png" width="100%"/></td>
</tr>
<tr>
<td align="center">(a) VGGT-Omega：363,419 点 + 7 个视锥</td>
<td align="center">(b) COLMAP：2,518 个稀疏点 + 7 个视锥</td>
</tr>
</table>

*图 4　7 张子集对比。VGGT 仍生成完整稠密墙面；COLMAP 稀疏点更零散，墙面覆盖明显变稀。*

<table>
<tr>
<td width="50%"><img src="../figures/surface/final_images_lite_vggt_surface.png" width="100%"/></td>
<td width="50%"><img src="../figures/pose/final_images_lite_aligned_overlay.png" width="100%"/></td>
</tr>
<tr>
<td align="center">(c) VGGT Poisson 表面（100,771 顶点 / 201,173 面）</td>
<td align="center">(d) 对齐叠加（绿/红含义同图 3d）</td>
</tr>
</table>

*图 5　7 张子集的表面与一致性。VGGT 表面在少量视角下仍保持整体形状，但边缘与未见区域的补全痕迹更明显；叠加图绿色比例下降，与 4.1 中 70.5% 的 1% 内比例一致。*

### 5.3 表面重建优化：PyMeshLab（MeshLab 2025.7）

§5.1/5.2 的表面由 Open3D 内置 Poisson（depth 9）生成，管道与背后的墙、机柜会被"糊"成一整块，边界处还有拉丝和碎屑。按"通用、无需训练、能直接投产"的标准对比了几个现成方案：

| 方案 | 版本 | 去噪 | 重建 | 本机结果 |
|---|---|---|---|---|
| Open3D Poisson（原） | 0.20 | 无 | Poisson + 密度分位裁剪 | 管道与墙糊连、边界拉丝 |
| Open3D TSDF | 0.20 | 深度置信度过滤 | 均匀 TSDF + Marching Cubes | 管道分离，未观测区留洞 |
| **PyMeshLab（采用）** | **MeshLab 2025.7 官方绑定** | **统计离群点 + 法向估计** | **Screened Poisson（Kazhdan）** | **管道/阀门/支管/墙面细节最完整** |
| NKSR | NVIDIA CVPR 2023 | 神经核隐式函数 | 需 torch 2.0 + cu118 预编译 wheel | 与本机 torch 2.15 + cu132 不兼容，未能安装 |

最终采用的管线（`surface_refine.py`）：

```
统计离群点去除（k=32，阈值 0.8）
  → 法向估计（k=16，朝向相机）
  → Screened Poisson（depth=10, samplespernode=2, pointweight=6, scale=1.05）
  → 按"到点云距离"裁剪 Poisson 封口外壳
  → 顶点色回填
```

**同一相机视角的管道特写（DSC_0636，ROI 223,831 点）**

<table>
<tr>
<td width="33%"><img src="../figures/surface/pipes_hero_compare.png" width="100%"/></td>
</tr>
</table>

*图 6a　左：原照片；中：Open3D Poisson（原表面）；右：PyMeshLab Screened Poisson。原方案的管道与支架糊成一片，绿色标签与砖缝丢失；PyMeshLab 四根管道、阀体、支管和墙面砖缝都保留。*

| 指标 | Open3D Poisson | Open3D TSDF | PyMeshLab |
|---|---|---|---|
| 输入点 | 223,831 | 223,831 | 220,876（剔除离群 1.3%） |
| 顶点 / 面 | 90,227 / 179,999 | 114,146 / 205,043 | 380,188 / 762,578 |
| 点→表面 中位 / p90 | 0.03% / 0.09% | 0.04% / 0.09% | **0.01% / 0.07%** |
| CPU 耗时 | ≈4 s | 0.3 s | 104 s |

<table>
<tr>
<td width="25%"><img src="../figures/surface/pipes_view_compare.png" width="100%"/></td>
</tr>
</table>

*图 6b　照片视角下的五列对比：原图 / 点云 / Open3D Poisson / TSDF / PyMeshLab。*

<table>
<tr>
<td width="25%"><img src="../figures/surface/pipes_closeup_compare.png" width="100%"/></td>
</tr>
</table>

*图 6c　斜视虚拟相机的近景对比。TSDF 在未观测区留白，PyMeshLab 保留观测到的表面并去掉了封口外壳。*

**观察与代价：**

- Open3D Poisson 在管道与墙之间生成连续"泥"，四根管被糊成一片；TSDF 结构与点云一致但不做任何补全，遮挡处直接留白。
- PyMeshLab 的表面最贴合点云（中位距离 0.01%），阀门、支管、砖缝都保留，是三者里最接近照片的。
- Poisson 天然会在开放边界"封口"，必须按到点云的距离裁掉外壳，否则斜视会看到一层多余包壳；该步骤已固化在脚本参数 `--mlab-trim` 中。
- 耗时 104 s 是 CPU 单进程结果；相比 VGGT 前向仍在同一量级，用于离线出图可接受。

**优化前的 Open3D 版本仍保留作对照**（`vggt_surface_optimized.glb`，3.5 MB，Poisson depth 10 + Taubin ×8 + 简化到 18 万面）：

<table>
<tr>
<td width="50%"><img src="../figures/surface/final_surface_base.png" width="100%"/></td>
<td width="50%"><img src="../figures/surface/final_surface_optimized.png" width="100%"/></td>
</tr>
<tr>
<td align="center">(a) 原 Poisson（depth=9）</td>
<td align="center">(b) Open3D 优化后（depth=10 + Taubin + 简化）</td>
</tr>
</table>

*图 6d　Open3D 内部优化前后：碎屑与高频噪点减少，但管道与墙的糊连问题没有解决。*

**全场景 GLB（7 张，PyMeshLab）**

对全部深度像素（1,446,400 点）做同一套管线，只把封口裁剪阈值改为包围盒的 0.8%，最后简化到 35 万面：

| 项目 | 数值 |
|---|---|
| 输入点 / 离群点剔除后 | 1,446,400 / 1,419,592 |
| Poisson 深度 / 耗时 | 10 / 171 s（CPU） |
| 封口裁剪阈值 | 0.024（0.8% × bbox 3.04） |
| 裁剪后 / 简化后 | 910,935v / 1,818,069f → **176,227v / 350,000f** |
| 点→表面 中位 / p90 | **0.02% / 0.09%** |
| GLB 大小 | **7.0 MB** |

<table>
<tr>
<td width="60%"><img src="../figures/surface/mlab_images_lite_full.png" width="100%"/></td>
</tr>
</table>

*图 6e　7 张的全场景 PyMeshLab 表面。机柜、橙色饰板、地板与管道组均连续；顶部管廊被裁成若干片是单侧观测 + 封口裁剪的结果（未观测的背面不虚构）。*

文件：[`vggt_surface_mlab_images_lite.glb`](../../methods/vggt_omega/outputs/surface_legacy/vggt_surface_mlab_images_lite.glb)、[`vggt_surface_pipes_mlab.glb`](../../methods/vggt_omega/outputs/surface_legacy/vggt_surface_pipes_mlab.glb)（管道特写）

14 张的全场景结果同样输出为 [`vggt_surface_mlab_images.glb`](../../methods/vggt_omega/outputs/surface_legacy/vggt_surface_mlab_images.glb)（2,834,070 点 → 176,509 顶点 / 350,000 面 / 7.0 MB，点→表面中位 0.02%）；由于 14 张的相机跨度更大，单侧观测的边界更多，裁剪后表面被分成若干块，完整度不如 7 张。

### 5.4 ABot-Recon 本地实测（CPU / GPU）

ABot-Recon 使用魔搭权重 `amap_cvlab/ABot-Recon`（3.8 GB），在**同一批 14/7 张影像**上本地运行；CPU 与 GPU 各跑一遍，模型加载与 2 帧预热均不计入耗时。

| 设备 | 14 张耗时 | 7 张耗时 | 秒/帧 | 中心 RMSE / 旋转 / RPE（14 张） | 中心 RMSE / 旋转 / RPE（7 张） |
|---|---:|---:|---:|---:|---:|
| CPU（32 线程） | **60.7 s** | **24.9 s** | 4.34 / 3.56 | 29.13% / 71.69° / 16.09° | 6.07% / 2.13° / 2.18° |
| RTX 3090（bf16） | **5.4 s** | **2.7 s** | **0.38** | 29.10% / 71.02° / 16.18° | 5.91% / 2.17° / 2.17° |

> 模型加载：CPU 4.5 s、GPU 1.9 s，均未计入。GPU 与 CPU 的精度几乎一致，说明 14 张的漂移不是数值/设备问题，而是模型在该序列上的真实行为。

| 指标 | VGGT 14 张 | ABot 14 张（GPU） | VGGT 7 张 | ABot 7 张（GPU） |
|---|---:|---:|---:|---:|
| 推理耗时（不含加载/预热） | 60.1 s¹ | **5.4 s** | 24.2 s¹ | **2.7 s** |
| 相机中心 RMSE（% 轨迹跨度） | 0.29% | **29.10%** | 0.25% | **5.91%** |
| 旋转误差均值 | 0.40° | **71.02°** | 0.34° | **2.17°** |
| 相邻帧 RPE-旋转（均值 / 最大） | 0.26° / 0.69° | **16.18° / 174.97°** | 0.16° / 0.25° | **2.17° / 3.40°** |
| 置信度 ≥0.3 的点数 | — | **1,233,464** | — | **672,002** |

> ¹ VGGT 为端到端耗时减去 8.1 s 模型加载的估算值；ABot 为实际 `infer` 计时。

<table>
<tr>
<td width="50%"><img src="../figures/cloud/final_abot_images_points.png" width="100%"/></td>
<td width="50%"><img src="../figures/cloud/final_abot_images_lite_points.png" width="100%"/></td>
</tr>
<tr>
<td align="center">(a) ABot 14 张：5.4 s（GPU），1.23M 点</td>
<td align="center">(b) ABot 7 张：2.7 s（GPU），0.67M 点</td>
</tr>
</table>

*图 7　ABot-Recon 本地世界点云（按高度着色蓝→黄；ABot 接口不返回 RGB，故与 VGGT 的彩色点云不可直接比外观）。14 张时中段出现明显错位/拖影，7 张时结构完整。*

**本地观察：**

- **7 张可用但精度低于 VGGT**：2.13° / 6.07%，比 VGGT 的 0.34° / 0.25% 差一个量级，但仍能看出场景整体结构。
- **14 张发生漂移**：最大相邻帧 RPE 达 **174.97°**，对应某一帧的位姿翻转；随后点云被拉成条带。说明 ABot 的 12 帧局部窗口在本段连续影像上仍会累积漂移，至少在当前关闭 loop closure 的默认设置下不稳定。
- **速度**：CPU 3.6–4.3 s/帧，GPU **0.38 s/帧**（14 张 5.4 s、7 张 2.7 s）；模型加载仅 4.5 s CPU / 1.9 s GPU，明显轻于 VGGT 的 8.1 s。

### 5.5 ZipMap 本地实测（GPU）

ZipMap 使用官方 `checkpoint_aff_inv.pt`（5.47 GB），同样在 14/7 张影像上本地运行；模型加载 6.9 s、2 帧预热不计入耗时，点云按 `depth_conf ≥ 0.5` 过滤。

| 指标 | VGGT 14 张 | ZipMap 14 张 | VGGT 7 张 | ZipMap 7 张 |
|---|---:|---:|---:|---:|
| 推理耗时（不含加载/预热） | 60.1 s¹ | **4.8 s** | 24.2 s¹ | **2.5 s** |
| 秒/帧 | 4.29 | **0.34** | 3.46 | **0.35** |
| 相机中心 RMSE（% 轨迹跨度） | 0.29% | **1.99%** | 0.25% | **0.49%** |
| 旋转误差均值 | 0.40° | **0.89°** | 0.34° | **0.91°** |
| 相邻帧 RPE-旋转（均值 / 最大） | 0.26° / 0.69° | **0.50° / 0.98°** | 0.16° / 0.25° | **0.34° / 0.64°** |
| 置信度 ≥0.5 的点数 | — | **2,538,200** | — | **1,269,100** |

> ¹ VGGT 为端到端耗时减去 8.1 s 模型加载的估算值；ZipMap 为实际 `infer` 计时（含图像预处理）。

<table>
<tr>
<td width="50%"><img src="../figures/cloud/final_zipmap_images_points_gpu.png" width="100%"/></td>
<td width="50%"><img src="../figures/cloud/final_zipmap_images_lite_points_gpu.png" width="100%"/></td>
</tr>
<tr>
<td align="center">(a) ZipMap 14 张：4.8 s，2.54M 点</td>
<td align="center">(b) ZipMap 7 张：2.5 s，1.27M 点</td>
</tr>
</table>

*图 8　ZipMap 本地世界点云（按高度着色）。14 张与 7 张都保持连续墙面与管线，未见 ABot 那种整段拉丝。*

**本地观察：**

- **精度**：14 张中心 1.99% / 旋转 0.89°，约为 VGGT 的 7 倍中心误差，但仍是同一量级；7 张为 0.49% / 0.91°，与 VGGT 的 0.25% / 0.34° 差距明显缩小。
- **速度**：GPU 0.34–0.35 s/帧，14 张 4.8 s，比 VGGT 的 60.1 s（CPU）快一个量级；即使与 VGGT README 的 1.2 s GPU 前向相比，ZipMap 的 4.8 s 也包含预处理与更稠密的输出。
- **点云**：2.54M / 1.27M 点，约为 VGGT 的 7–8 倍，墙面覆盖更密；但点云一致性仍需用 COLMAP 稀疏点探针进一步量化（本次先给点数与截图）。

### 5.6 GLUEMAP 本地实测（GPU，coarse + 三角化）

GLUEMAP 使用 Pi3（3.83 GB）+ SALAD（352 MB）+ VGGSfM tracker + Ceres 2.2 全局 BA，关闭 Doppelgangers。由于 pycolmap 4.2 的 BA 接口只接受其内置 pyceres 类型，与 GLUEMAP refine 使用的独立 pyceres 不兼容，本次按官方 `--coarse_only` 输出位姿，再用 `pycolmap.triangulate_points` 在 coarse 位姿上三角化 SIFT 点。

| 指标 | VGGT 14 张 | GLUEMAP 14 张 | VGGT 7 张 | GLUEMAP 7 张 |
|---|---:|---:|---:|---:|
| 流水线总耗时（含模型加载） | 68.2 s | **46.9 s** | 32.3 s | **19.6 s** |
| 扣除模型加载 | 60.1 s | **37.4 s** | 24.2 s | **10.7 s** |
| 相机中心 RMSE（% 轨迹跨度） | 0.29% | **2.66%** | 0.25% | **0.47%** |
| 旋转误差均值 | 0.40° | **0.84°** | 0.34° | **2.01°** |
| 相邻帧 RPE-旋转（均值 / 最大） | 0.26° / 0.69° | **0.70° / 1.31°** | 0.16° / 0.25° | **0.27° / 0.42°** |
| 三角化点数 | 323,806 | **24,195** | 363,419 | **12,397** |

> 模型加载：SALAD 预处理 5.50 s / 5.12 s，Pi3 star 3.98 s / 3.75 s；上表“扣除模型加载”= 总耗时 − 这两项。上表耗时是 `--coarse_only` 位姿流水线；带 SIFT 三角化的完整 14 张运行 wall 为 **85.1 s**（含加载），即三角化约多 38 s。coarse 模式不输出稠密深度/网格。

<table>
<tr>
<td width="50%"><img src="../figures/cloud/final_gluemap_images_points.png" width="100%"/></td>
<td width="50%"><img src="../figures/cloud/final_gluemap_images_lite_points.png" width="100%"/></td>
</tr>
<tr>
<td align="center">(a) GLUEMAP 14 张：24,195 个 SIFT 三角化点 + 14 视锥</td>
<td align="center">(b) GLUEMAP 7 张：12,397 点 + 7 视锥</td>
</tr>
</table>

*图 9　GLUEMAP 位姿 + SIFT 三角化点云。点云是稀疏特征点（按高度着色），不是稠密表面；14 张覆盖范围明显小于 ZipMap/VGGT。*

**本地观察：**

- **14 张位姿很好**：中心 2.66% / 旋转 0.84° / RPE 0.70°，旋转误差与 ZipMap（0.89°）相当，优于 ABot。
- **7 张中心好、旋转偏弱**：中心 0.47% 接近 VGGT（0.25%），但旋转 2.01° 明显高于 VGGT/ZipMap；少帧时全局旋转平均的约束不足。
- **速度**：扣除加载后 37.4 s / 10.7 s，比 ZipMap（4.8 / 2.5 s）慢，主要花在 SIFT、retrieval 与全局 BA；但仍快于 VGGT 的 CPU 60.1 s。
- **点云**：只有 24k / 12k 稀疏三角化点，且无 RGB/稠密深度；适合做位姿与稀疏结构验证，不适合直接当稠密底图。

### 5.7 五种方案同数据汇总

| 方法 | 14 张 中心 / 旋转 / RPE | 14 张 点数 | 14 张 耗时¹ | 7 张 中心 / 旋转 / RPE | 7 张 点数 | 7 张 耗时¹ |
|---|---:|---:|---:|---:|---:|---:|
| **VGGT-Omega** | **0.29% / 0.40° / 0.26°** | 323,806 | 60.1 s（CPU） | **0.25% / 0.34° / 0.16°** | 363,419 | 24.2 s（CPU） |
| **COLMAP** | 参考 | 3,280 | 13.8 s（CPU） | **0.03% / 0.07° / 0.02°** | 2,518 | 9.6 s（CPU） |
| **ZipMap** | 1.99% / 0.89° / 0.50° | **2,538,200** | **4.8 s（GPU）** | 0.49% / 0.91° / 0.34° | **1,269,100** | **2.5 s（GPU）** |
| **GLUEMAP** | 2.66% / 0.84° / 0.70° | 24,195 | 37.4 s（GPU） | 0.47% / **2.01°** / 0.27° | 12,397 | 10.7 s（GPU） |
| **ABot-Recon** | 29.10% / 71.02° / 16.18° | 1,233,464 | 5.4 s（GPU） | 5.91% / 2.17° / 2.17° | 672,002 | 2.7 s（GPU） |

> ¹ 均不含模型加载与预热。VGGT/COLMAP 为 CPU；ZipMap/GLUEMAP/ABot 为 RTX 3090。ABot 的 CPU 耗时为 60.7 s / 24.9 s。GLUEMAP 37.4 s 为 coarse 位姿流水线，点云由 SIFT 三角化另加约 38 s（14 张完整运行 wall 85.1 s）；未跑完 refined BA。

**结论：**

- **精度**：14 张上 VGGT 仍是最好的综合位姿（0.29% / 0.40°）；GLUEMAP 与 ZipMap 次之，旋转误差都在 0.9° 内；ABot 在本段 14 张上失效。7 张上 VGGT 与 GLUEMAP 中心都很好，GLUEMAP 旋转偏弱；ABot 仍明显落后。
- **速度**：GPU 上 ZipMap 最快（4.8 s / 2.5 s），ABot 次之（5.4 s / 2.7 s），GLUEMAP 因 SIFT+全局 BA 为 37.4 s / 10.7 s；VGGT 在 CPU 为 60.1 s，但仓库读数 GPU 前向仅约 1.2 s。
- **点云状态**：ZipMap 最密（2.5M）且稳定；VGGT 32 万带色点云最均衡；GLUEMAP/COLMAP 只有稀疏点；ABot 点多但 14 张漂移，不可直接用。

### 5.8 复现状态

| 方案 | 代码 | 权重 | 本地结果 |
|---|---|---|---|
| ABot-Recon | ✅ | ✅ 魔搭 3.8 GB | ✅ 14/7 张，见 5.4 |
| ZipMap | ✅ | ✅ 官方 5.47 GB | ✅ 14/7 张，见 5.5 |
| GLUEMAP | ✅ | ✅ Pi3 3.83 GB + SALAD + VGGSfM | ✅ coarse+三角化 14/7 张，见 5.6 |
| 表面重建（PyMeshLab） | ✅ pip 安装 | 无 | ✅ 管道特写与全场景 GLB，见 5.3 |

> 只记录本地实际结果，不引用论文公开指标。GLUEMAP 的 refined BA 因 pycolmap 4.2 只接受其内置 pyceres 类型而未跑通；coarse 位姿与三角化点云不受影响。

---

## 6. 结果分析

### 6.1 精度：VGGT 已达到 COLMAP 量级

- **相机几何**：0.40° 的平均旋转误差、0.29% 的中心误差，已经低于多数实际应用（如三维巡检、AR 锚定、粗略测量）的容忍阈值。相邻帧 RPE 0.26° 说明误差不是靠全局平均"抹平"的，而是逐帧相对运动也准确。
- **稠密表面**：点云中位一致性 0.40% 轨迹跨度，说明 VGGT 的深度图与 COLMAP 三角化点在表面上重合。对 6220×4141 的输入，VGGT 内部深度仅 416×624，因此高频细节会被平滑；这也是 p90 与边缘误差的主要来源。
- **VGGT 的优势**：一次前馈同时得到位姿、内参、深度、置信度与稠密点云，不需要特征匹配、初始图像对、三角化与 BA 调参。
- **COLMAP 的优势**：稀疏点来自多视几何约束，局部精度高，且有 track、重投影误差、内参模型等可审计量；对弱纹理区域，稀疏点虽然少，但一旦建立通常更"硬"。

### 6.2 效率：CPU 与 GPU 是两套结论

- **纯 CPU**：COLMAP 约 1 s/图，VGGT 约 4 s/图。VGGT 的 1B 参数在 CPU 上无法发挥，且 8.1 s 模型加载对小数据集摊薄明显。
- **有 GPU**：VGGT 预热后 14 帧前向 1.2 s，端到端（含预处理）仍在秒级；COLMAP 的 SIFT 与 BA 主要吃 CPU，13.8 s 难以进一步压缩。**若追求吞吐，VGGT + GPU 明显占优。**
- **内存**：VGGT 9–11 GB 可控；COLMAP 17–19 GB，主要来自全分辨率图像与 SIFT/BA。高分辨率影像下 COLMAP 的内存压力更大。
- **扩展性**：COLMAP 穷举匹配为 O(n²)，帧数增大时匹配开销快速上升；VGGT 的全局注意力随帧数增长，长序列需要分块/滑窗。两者在大规模场景都需要工程化拆分。

### 6.3 稳定性与工程风险

- **COLMAP**：本次 7 张 5 次运行中 1 次退化（34% 位姿漂移、点数从 2.5k 降到 1.8k、最少观测 34）。这类退化在弱纹理、少帧、短基线场景并不罕见；上线需加自动质检与重试。
- **VGGT**：确定性好、无匹配失败问题，但置信度低的区域（天空、纯色墙面、反光金属）可能产生"拉丝"或错误补全；本次表面在边界处可见白色拉丝，工程上应结合置信度裁剪与多视角一致性过滤。
- **共同限制**：两者都只恢复到相似变换，**绝对尺度未知**；VGGT 的深度分辨率固定，不能直接替代高精度测量。

### 6.4 产物形态

| 产物 | VGGT-Omega | COLMAP |
|---|---|---|
| 相机位姿/内参 | ✅ 每帧 | ✅ 每帧 |
| 稠密深度图 | ✅ 416×624 | ❌（需 MVS） |
| 稠密带色点云 | ✅ 32–36 万点 | ❌（稀疏 2.5–3.3 千点） |
| 三角化 track | ❌ | ✅ |
| 重投影误差 | ❌ | ✅ |
| 表面网格 | ✅ 直接 Poisson | 需 MVS + 网格化 |
| 置信度 | ✅ 逐像素 | 无（有 track 长度等） |

---

## 7. 选型建议

| 场景 | 建议 |
|---|---|
| 快速预览、数字孪生底图、稠密点云/网格、少图（≤20 张） | **VGGT-Omega**：位姿最稳、带色稠密点云，一步出结果。 |
| 最高吞吐、GPU 充足、要稠密点云 | **ZipMap**：0.34 s/帧、2.5M 点，精度略低于 VGGT 但仍在 1–2% / 1° 内。 |
| 需要全局 SfM 式位姿 + 稀疏结构、可接受 SIFT/BA 开销 | **GLUEMAP**：14 张旋转 0.84°，中心 2.66%，输出 COLMAP 兼容稀疏模型。 |
| 仅 CPU、图像分辨率极高、帧数多 | **COLMAP**：CPU 效率最好，但注意内存与穷举匹配开销。 |
| 流式视频、短片段 | **ABot**：7 张可用，14 张在本段会漂移，上线前必须加质检/回环。 |
| 生产级稳健方案 | **混合**：ZipMap/VGGT 快速初始化 + COLMAP 精化/验证；GLUEMAP 作为可审计的全局 SfM 备选。 |

**一句话总结：** 在本机房场景、14 张影像上，VGGT-Omega 的相机位姿与稠密几何已经与 COLMAP 高度一致（0.29% / 0.40°）；2026 方案中 ZipMap 速度与点云密度最强（4.8 s / 2.5M 点，0.89° / 1.99%），GLUEMAP 位姿接近但点云稀疏（37.4 s / 24k 点），ABot 在 14 张上不稳定。效率上，“CPU 看 COLMAP、GPU 吞吐看 ZipMap、要稠密一步到位看 VGGT”。

---

## 8. 复现命令

> 本节数字产生时的脚本（`scene_reconstruction.py` / `surface_refine.py` / 旧版基线脚本）已重构为 ``sota-real-3d-reconstruction`` 子命令，
> 对应关系：`test.sh` → ``sota-real-3d-reconstruction reconstruct``，旧版 `run_*.py` → ``sota-real-3d-reconstruction baseline <method>``，
> 各方案适配器现位于 `methods/<name>/adapter.py`；`surface_refine.py` → ``sota-real-3d-reconstruction surface roi``。完整命令见 [report.md §7](pipeline_benchmark_2026-12-04.md#7-复现命令)。
> 下面仅保留 GLUEMAP 当时的原始运行方式（在 GLUEMAP 自己的环境里）：

```bash
# GLUEMAP（Pi3 + SALAD + VGGSfM，coarse_only；需 GLUEMAP 自带环境）
cd <gluemap 仓库>
PYTHONPATH=<gluemap>:<LightGlue> python demo.py --config configs/example.yaml \
  --images_path samples/images --write_path methods/gluemap/outputs/gluemap_images \
  --skip_doppelgangers --coarse_only
# 回到本项目，只做评估（sparse 目录即上面的 --write_path）
uv run sota-real-3d-reconstruction baseline gluemap --sparse methods/gluemap/outputs/gluemap_images/coarse --set images
```

> GLUEMAP 的 refined 点云用 `--coarse_only` 关闭；需要三角化点时去掉该参数，流程会在 `coarse_triangulated` 写出 SIFT 点后因 pycolmap 4.2/pyceres ABI 停止（位姿与三角化结果仍有效）。

原始效率/输出统计见 [`metrics/raw/metrics.json`](../metrics/raw/metrics.json)（首轮自动采集记录；其中 7 张 COLMAP 恰为 4.3 所述的退化运行，稳定值以本报告表格为准）。

---

## 附录 A　指标定义

| 指标 | 定义 |
|---|---|
| 相机中心 RMSE（% 轨迹跨度） | 相似变换对齐后，各相机中心误差的均方根 ÷ 参考相机中心包围盒对角线 |
| 旋转误差 | 对齐后相机光轴旋转的测地角误差（度） |
| RPE-旋转 | 相邻帧相对旋转与参考相对旋转的夹角（度），不受全局相似变换影响 |
| RPE-方向 | 相邻帧基线方向与参考基线方向的夹角（度） |
| 点云中位距离 | 参考 COLMAP 稀疏点到待评点云最近邻距离的中位数 ÷ 轨迹跨度 |
| 1% 内比例 | 最近邻距离小于 1% 轨迹跨度的参考点占比 |

## 附录 B　原始数据摘要

| 数据 | VGGT 耗时 / 峰值内存 / 点数 | COLMAP 耗时 / 峰值内存 / 点数 | COLMAP 重投影 / 平均 track |
|---|---|---|---|
| 14 张 | 68.2 s / 9.4 GB / 323,806 | 13.8 s / 17.1 GB / 3,280 | 0.573 px / 3.71 |
| 7 张 | 32.3 s / 10.8 GB / 363,419 | 9.6 s / 18.8 GB / 2,518² | 0.520 px / 3.32 |

> ² 取 3 次稳定运行的典型值；退化运行为 1,757 点。
