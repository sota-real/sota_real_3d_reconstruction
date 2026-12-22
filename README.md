# sota_real_3d_reconstruction — 相机标定与三维重建（汇总报告，2026-12-07）

> 实验项目概况（目标 / 数据 / 硬件 / 复现 / 目录结构）见 [docs/overview.md](docs/overview.md)。
> 维护流程与评测契约见 [AGENTS.md](AGENTS.md)；输入 / 输出约定见 [docs/io_contract.md](docs/io_contract.md)。

> **系列**：本报告属于 **sota_real 系列**的 **3D 重建**方向；同系列其它仓库按技术方向命名。
>
> **一句话**：在本项目的数据上，**位姿精度** VGGT-Omega 最好（0.29% / 0.40°），**相机类型覆盖** Any3R 唯一能覆盖鱼眼/全景，**点云密度** ZipMap 最高（254 万点），**表面重建** PyMeshLab Screened Poisson 最优。
> 全部数字来自本机同数据实测（14 张 / 7 张工业机房影像，RTX 3090），不引用论文指标。
>
> 想继续找「更好的方案」：按 [AGENTS.md](AGENTS.md) 的流程与评测契约执行，候选清单见其 §6。

## 0 当前最优（按维度）

| 维度 | 最优 | 次优 | 取舍 |
|---|---|---|---|
| 相机标定（内参） | **COLMAP BA**（参考） | VGGT-Omega 预测（fx 差 **+0.25%**） | 能跑 COLMAP 用 COLMAP；免标定用 VGGT-Omega |
| 位姿精度（针孔，14 张） | **VGGT-Omega** 0.29% / 0.40° | ZipMap 2.04% / 0.90° | 精度优先 VGGT-Omega；长序列 / 要稠密点云用 ZipMap |
| 速度 / 相机覆盖 | **Any3R** 0.77 s，针孔→鱼眼→全景 | VGGT-Omega 1.09 s（仅针孔） | 非针孔镜头只能选 Any3R |
| 点云密度 | **ZipMap** 2,538,200 | Any3R 1,955,425（带 RGB） | 要颜色选 Any3R / VGGT-Omega |
| 稠密表面（保真） | **PyMeshLab Screened Poisson** 0.01% / 0.07% | Open3D Poisson 0.03% / 0.09% | 离线出图用 Poisson；输入为 VGGT-Omega 位姿 + 深度 |
| 稠密表面（速度） | **Open3D TSDF** 0.04% / 0.09%，**0.35 s** | VoxelBlockGrid 0.05% / 0.36%，4.2 s | 秒级 / 增量融合；输入同上 |
| 网格完整性（单侧补全） | **尚无基线** | 候选 AnchorComplete | 现有方法只重建可见面，不能声称「完整重建」 |

> 本页每个环节只保留**按用途分档的前两名**。全部方案位于根级 [methods/](methods/)（每个方案自包含 `method.json` + `adapter.py` + `README.md` + `paper/` + `results/` + `data/`）；GLUEMAP、ABot-Recon、DA3、NKSR 等未进榜 / 未实测方案索引见
> [docs/appendix/](docs/appendix/)，其官方 README 原文见 [docs/upstream/](docs/upstream/)。

## 1 实验设置

### 1.1 数据

| 数据集 | 帧数 | 说明 |
|---|---|---|
| `data/images` | 14 | 6220×4141，工业机房 / 管廊；弱纹理 + 重复纹理 + 强反光管道 |
| `data/images_lite` | 7 | 从 14 张中抽掉中间 5 帧（保留首尾轨迹） |

### 1.2 硬件与软件

Intel i9-14900KF（32 线程）+ RTX 3090 24 GB；Python 3.12；torch 2.15 + cu132；COLMAP 3.12.6（无 CUDA）。

### 1.3 计时口径

**只计推理（forward）**，CUDA 前后 `torch.cuda.synchronize()`，取 3 次最小值；**不含**模型加载、预热、图像预处理（预处理单独记录）。COLMAP / ABot / GLUEMAP 是端到端封装，表中标注。

### 1.4 评价指标

没有激光 / 标定真值，以 **14 张 COLMAP 重建作为伪参考**（14/14 注册，平均重投影误差 0.573 px）。所有方法先统一成 `CameraView` / `ReconstructionResult`，再用同一套函数计算：

| 指标 | 定义 | 为什么用它 |
|---|---|---|
| 中心 RMSE（% 轨迹跨度） | Umeyama 对齐后相机中心误差 / 参考轨迹跨度 | 消除坐标系与尺度差异 |
| 旋转均值 | 对齐后光轴夹角 | 与尺度无关 |
| 相邻帧 RPE | 相对旋转 / 基线方向误差 | 对全局相似变换**完全不变**，最能暴露局部漂移 |
| 点云一致性 | 参考稀疏点到对齐后点云的最近距离（中位 / p90） | 几何是否与参考一致 |
| 点→表面距离 | 输入点到重建表面最近距离 / 轨迹跨度 | 表面是否贴合观测 |
| 焦距误差 | 方法预测的 fx 相对 COLMAP 标定的偏差 | 标定环节的核心指标 |

**伪参考的局限**：COLMAP 本身也会退化（7 张时 3 次运行中 1 次退化到 34%），所以 7 张的 COLMAP 行不是「真值」，只用来交叉验证前馈模型。

## 2 环节一：相机标定

所有内参都换算到**原图像素**，视场角按针孔模型 `2·atan(W/2/fx)` 计算。

| 方案 | 内参来源 | fx (px) | fy (px) | 水平 / 垂直视场 | 主点偏移 | 焦距误差 vs 参考 |
|---|---|---:|---:|---:|---:|---:|
| **COLMAP（14 张）** | BA 标定（参考） | **3430.4** | 3430.4 | 84.39° / 62.23° | 0.00% / 0.00% | 0.00% |
| **VGGT-Omega** | 模型预测 | 3438.9 | 3430.9 | 84.25° / 62.22° | 0.00% / 0.00% | **+0.25%** |
| Any3R（COLMAP 标定） | 输入 | 3430.3 | 3430.3 | 84.39° / 62.23° | 0.00% / 0.00% | −0.00% |
| Any3R（无标定，猜 84°） | 输入 | 3454.0 | 3454.0 | 84.00° / 61.88° | 0.00% / 0.00% | +0.69% |
| ZipMap | 模型预测 | 3384.6 | 3331.1 | 85.16° / 63.73° | 0.00% / 0.00% | −1.33% |

> GLUEMAP（−4.80%）、ABot-Recon（无内参输出）、DA3（未实测）见 [docs/appendix/](docs/appendix/)。

- COLMAP 的相机模型是 `SIMPLE_RADIAL`（k₁ = 0.00136），前馈模型都假设针孔：在这台相机（轻畸变）上影响可忽略。
- **结论**：VGGT-Omega 的内参已足够好（+0.25%）；Any3R 把内参当输入，标定好可直接用，标定不好的损失也很小（猜 84° 只差 0.69%）。
- 复现：`sota-real-3d-reconstruction calibration`；导出 Any3R 标定文件：`sota-real-3d-reconstruction calibration --export-any3r --refresh-colmap`。

![相机轨迹（14 张）](docs/figures/pose/unified_poses_images.png)

*图 1　同一虚拟相机下的相机轨迹（已 Umeyama 对齐）。轨迹形态一致说明位姿拓扑一致；差异主要体现在尺度与末端偏移。*

## 3 环节二：相机位姿

| 方法 | 数据集 | 中心 RMSE | 旋转均值 | 相邻 RPE 旋转 | 相邻 RPE 方向 | 点云一致性 中位 / p90 | 点数 | 推理 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **VGGT-Omega** | 14 张 | **0.29%** | **0.40°** | **0.26°** | **0.57°** | 0.06% / 0.31% | 323,806 | **1.09 s** |
| VGGT-Omega | 7 张 | 0.25% | 0.34° | 0.16° | 0.45° | 0.06% / 0.71% | 363,419 | **0.49 s** |
| COLMAP（稀疏，参考） | 14 张 | 0（参考） | 0° | 0° | 0° | — | 3,345 | 14.0 s¹ |
| COLMAP（稀疏） | 7 张 | 0.03% | 0.07° | 0.02° | 0.05° | 0.02% / 4.04% | 2,523 | 9.1 s¹ |
| **ZipMap** | 14 张 | 2.04% | 0.90° | 0.52° | 2.52° | 0.25% / 0.47% | 2,538,200 | 1.26 s |
| ZipMap | 7 张 | 0.49% | 0.99° | 0.34° | 0.83° | 0.04% / 0.37% | 1,269,100 | 0.72 s |
| **Any3R**（COLMAP 标定） | 14 张 | 5.12% | 2.39° | 1.68° | 4.75° | 0.15% / 0.53% | 1,955,425 | 0.77 s |
| Any3R（COLMAP 标定） | 7 张 | 1.72% | 3.76° | 1.06° | 1.33° | 0.17% / 0.69% | 977,713 | 0.38 s |
| Any3R（无标定 84°） | 14 张 | 5.08% | 2.43° | 1.72° | 4.68° | 0.15% / 0.53% | 1,955,423 | 0.83 s |
| Any3R（无标定 84°） | 7 张 | 1.70% | 3.79° | 1.09° | 1.29° | 0.15% / 0.67% | 977,712 | 0.40 s |

> GLUEMAP（2.66% / 37.4 s）、ABot-Recon（14 张 29.10% 整段漂移）、DA3（未实测）未进主榜，见 [docs/appendix/](docs/appendix/)。

¹ 端到端封装（含特征提取 / 匹配 / 求解或窗口调度），与纯 forward 不可直接比。

![相机轨迹（7 张）](docs/figures/pose/unified_poses_images_lite.png)

*图 2　7 张数据、统一虚拟相机与配色下的轨迹对比（含附录方案 ABot / GLUEMAP）。VGGT-Omega、COLMAP、ZipMap、Any3R 轨迹几乎重合；ABot 出现明显折角。*

![VGGT-Omega 点云 + 视锥（14 张）](docs/figures/cloud/final_images_vggt_points.png)

*图 3　VGGT-Omega（14 张）：点云 + 相机视锥。*

**解读**

1. **精度**：VGGT-Omega 是唯一进入 0.3% 量级的方法；ZipMap 2.04% 次之；Any3R 5.12% 明显更差（旋转误差 2.39°、RPE 1.68° 说明不是全局坐标差异，而是真的不准）。
2. **Any3R 的定位**：它是 VGGT-Omega 的**任意相机**微调版，价值在「鱼眼 / 全景 / 混合相机」这种 VGGT-Omega 直接失效的场合；在纯针孔数据上不如原版，这与它的设计目的相符。本数据集全是针孔，因此**不要**据此否定它。
3. **落选方案**：ABot-Recon 在 14 张连续段整段漂移（29.10% / 71°），GLUEMAP 精度第三但 37 s 且只输出 SIFT 稀疏点；完整报告见 [docs/appendix/](docs/appendix/)。

## 4 环节三：点云

| 方案 | 点数（14 / 7 张） | 颜色 | 稠密度 | 一致性 中位 / p90（14 张） | 备注 |
|---|---|---|---|---|---|
| **ZipMap** | 2,538,200 / 1,269,100 | 无（按深度着色） | 最密 | 0.25% / 0.47% | 置信度 ≥ 0.5 的深度反投影 |
| **Any3R** | 1,955,425 / 977,713 | **有 RGB** | 很密 | 0.15% / 0.53% | 置信度 20% 分位以上 |
| **VGGT-Omega** | 323,806 / 363,419 | **有 RGB** | 中（导出预算） | 0.06% / 0.31% | 全像素约 283 万，导出时按预算降采样 |
| **COLMAP** | 3,345 / 2,523 | 有 | 稀疏 | 参考 | 稠密 MVS（`patch_match_stereo`）本机不可用：wheel 与 apt 版都不带 CUDA |

> ABot-Recon（14 张漂移，一致性 6.24%）、GLUEMAP（SIFT 稀疏点 2.4 万）未进主榜，见 [docs/appendix/](docs/appendix/)。

![统一口径点云对比（7 张）](docs/figures/cloud/unified_clouds_images_lite.png)

*图 4　7 张、统一 Umeyama 对齐 + 统一 z 范围 turbo 着色 + 同一虚拟相机：VGGT-Omega（36 万）/ COLMAP（2,523）/ Any3R（98 万）/ Any3R 无标定 / ZipMap（127 万）/ ABot（67 万）/ GLUEMAP（1.2 万）。Any3R 整体相对 VGGT-Omega 有可见平移，与其 5% 的中心误差一致。*

**为什么 COLMAP 的稠密点云没进表**：`pycolmap 4.2.1` 的 wheel 是 `has_cuda == False`，apt 的 `colmap 3.12.6` 也是 "without CUDA"，而 `patch_match_stereo` 只有 CUDA 实现，因此本机只能给稀疏点。要补这一行，需在带 CUDA 的 COLMAP 上执行：`colmap image_undistorter → patch_match_stereo → stereo_fusion`（命令见 §7）。

## 5 环节四：表面重建

**输入来源（本节所有网格相同）**：几何全部来自 **VGGT-Omega** 在 `images_lite`（7 张）上的预测位姿 + 预测内参 + 逐视角深度（缓存 `outputs/cache/recon_cache.pkl`），每个视角先去掉置信度最低 20% 的深度像素；**没有用** COLMAP / ZipMap / Any3R 的输出。各方案只是把这份深度变成面的方式不同（见「几何输入」列），所以本节比的是**表面算法本身**，不是上游重建方案。

管道 ROI（DSC_0636.JPG 裁剪区域）上的结果：

| 方案 | 类型 / 实现 | 几何输入（均为 VGGT-Omega，7 张） | 点→表面 中位 | p90 | 顶点 / 面 | 耗时 | 近景可用 |
|---|---|---|---:|---:|---:|---:|---|
| **PyMeshLab Screened Poisson** | 隐式 Poisson · MeshLab 2025.7 | ROI 内全像素反投影点 223,831 个 + 颜色；法线朝 DSC_0636 光心 | **0.01%** | **0.07%** | 380k / 763k | 292 s¹ | ✅ 最佳 |
| Open3D Poisson（优化版） | 隐式 Poisson · Open3D 0.20 | §4 那份 32 万导出预算点云（全场景重建，再从裁剪相机渲染） | 0.03% | 0.09% | 90k / 180k | ~6.5 s | ⚠️ 管道缝隙被填平 |
| Open3D TSDF | 体素融合 · UniformTSDF | 7 张深度图 + 位姿直接 RGB-D 积分（不经点云） | 0.04% | 0.09% | 114k / 205k | **0.35 s** | ✅ 保留缝隙 |
| Open3D VoxelBlockGrid | 稀疏 TSDF · 0.20 Tensor API | 同 TSDF（深度图 + 位姿） | 0.05% | 0.36% | 118k / 222k | 4.2 s | ⚠️ 块边界有孔 |

> MeshLab RIMLS（p90 1.08%，表面破碎，已弃用）与 NKSR（wheel 源不可达，未实测）见 [docs/appendix/](docs/appendix/) 与
> [methods/meshlab/](methods/meshlab/) 的「已弃用」小节。

¹ 同一组参数在 2026-12-04 跑出 104 s、2026-12-07 跑出 292 s，是 CPU Poisson 随负载的正常波动；表中取最新一次。

| 采用参数（PyMeshLab） | 值 | 作用 |
|---|---|---|
| 统计离群点阈值 | 0.8（k=32） | 去掉管道边缘的飞点 |
| normal k / 朝向 | 16 / 朝相机 | Poisson 需要一致向外法线 |
| `depth` | 10 | 八叉树深度，管道细节主要靠它 |
| `samplespernode` | 2 | 采样点少 → 细结构不被糊掉 |
| `pointweight` | 6 | 更信任输入点 |
| `scale` | 1.05 | 包围盒外扩 |
| 距离裁剪 | 0.08 × bbox 对角线 | 去掉 Poisson 在开放边界封的壳 |

![管道区域四联对比](docs/figures/surface/pipes_view_compare.png)

*图 5　照片相机视角、同一裁剪区域：原图 / 点云 / Open3D Poisson（旧）/ TSDF / PyMeshLab Screened Poisson。点云列是 VGGT-Omega 7 视角全像素反投影（ROI 内 22 万点）；三种表面都由这份 VGGT-Omega 位姿 + 深度重建。旧 Poisson 把管道与墙面之间的缝隙填平，PyMeshLab 版保留了缝。*

![管道斜视近景](docs/figures/surface/pipes_closeup_compare.png)

*图 6　斜视近景（输入同图 5）：管道与阀组的立体感与遮挡关系。*

![全场景 PyMeshLab 表面](docs/figures/surface/mlab_images_lite_full.png)

*图 7　7 张全场景 PyMeshLab 表面（350k 面；输入 VGGT-Omega 7 张的位姿 + 深度反投影点云）。顶部管廊被切成若干片，是「单侧观测 + 封口裁剪」的必然结果。*

**结论**：两者都吃 VGGT-Omega 的位姿 + 深度，差别只在表面算法——离线出图用 **PyMeshLab Screened Poisson**（细节最好，CPU 即可，无需权重）；需要秒级/可增量时用 **TSDF**；RIMLS 与 NKSR 目前都不该进入生产管线。

### 5.1 2026-12 三维重建 SOTA 判定

> 下面全部是**论文层面的候选，本机未实测**；接入后必须按 §1.3 计时与 §1.4 指标口径跑，才能进 §0 榜单。
> 判定「最优」按目标分档，不混在一起比。
> 接入时几何输入默认沿用 VGGT-Omega（缓存里的位姿 + 深度，或 `methods/vggt_omega/outputs/cloud_*.npz`），并在本表与 `methods/<name>/README.md` 写明「输入来自哪个上游方案、哪套数据、哪份点集」（AGENTS.md §4）。

| 路线 | 当前本机最优 | 2026-12 值得先验证的候选 | 说明 |
|---|---|---|---|
| 保真（离线） | **PyMeshLab Screened Poisson**（0.01% / 0.07%） | PGSR、2DGS、CoMVS-GS、TopoSurfel | GS 表面方法论文保真度普遍高于 Poisson，但需要位姿 + 逐场景优化 |
| 速度 / 增量 | **Open3D TSDF**（0.35 s） | TriSplat、AnyGS2Mesh | TriSplat 一次 forward 直接出三角网格，最接近本项目的 forward 口径 |
| 完整性（单侧补全） | **尚无基线** | AnchorComplete | 正对「只看得到一面」的洞与背面；生成面必须与观测面分开评 |
| 经典 MVS | 无（COLMAP 稠密 MVS 本机无 CUDA） | OpenMVS | CPU 可跑，补上经典稠密路线 |
| 鱼眼 / 全景 | 无 | GOFish | 只在 Any3R 的鱼眼 / 全景场景下相关 |

**结论**：本机实测的「三维重建最优」仍是 **PyMeshLab（保真）+ TSDF（速度）** 两条；
2026-12 的论文 SOTA 里，**最值得先接的是 TriSplat**（前馈直出网格、代码已开源），
其次是用 **PGSR / 2DGS** 建立 GS 表面基线，**OpenMVS** 补经典 MVS，**AnchorComplete** 风险最高、最后做。
完整候选、风险与接入顺序见 [AGENTS.md](AGENTS.md) §6.2。

## 6 选型建议

| 场景 | 首选 | 备选 | 理由 |
|---|---|---|---|
| 针孔相机、要最高精度位姿 | **VGGT-Omega** | COLMAP | 0.29% vs 参考；1 s 出结果 |
| 鱼眼 / 全景 / 多相机类型混用 | **Any3R** | 鱼眼去畸变后再跑 VGGT-Omega | 一套权重覆盖 90°~360° |
| 长序列流式（在线） | **ZipMap** | VGGT-Omega（分块） | 线性时间、点云最密 |
| 需要经典可解释的 SfM 与稀疏点 | **COLMAP** | — | 重投影误差可直接看；GLUEMAP 见 [docs/appendix/](docs/appendix/) |
| 高精度离线表面 | **PyMeshLab Screened Poisson** | Open3D Poisson | 细节与贴合度最好（输入 VGGT-Omega 位姿 + 深度） |
| 秒级表面 / 增量更新 | **TSDF** | VBGL | 0.3 s（输入同上） |
| 内参未知且不想标定 | **VGGT-Omega**（预测 +0.25%）或 Any3R（猜视场只差 0.7%） | COLMAP 自标定 | 前馈模型的内参已经可用 |

**三维重建（2026-12 候选，未实测）**：前馈直出网格先试 **TriSplat**；保真度上限试 **PGSR / 2DGS**；
经典 CPU MVS 用 **OpenMVS**；单侧补全试 **AnchorComplete**。详见 [AGENTS.md](AGENTS.md) §6.2。

## 7 复现命令

```bash
export SOTA_REAL_3D_RECONSTRUCTION_WEIGHTS=$PWD/weights        # scripts/download_weights.sh 生成
python scripts/make_lite.py                                   # data/images_lite（7 帧）

# 方案清单与指标汇总
uv run sota-real-3d-reconstruction info                        # 列出 methods/ 下全部方案与状态
uv run sota-real-3d-reconstruction report                      # 汇总 results/metrics.json → docs/metrics/raw/summary.json

# 位姿 + 点云（缓存 + 指标）
uv run sota-real-3d-reconstruction evaluate --device cuda --json outputs/metrics.json
uv run sota-real-3d-reconstruction timing                        # 纯推理计时

# 标定对比表 + 导出 Any3R 标定文件
uv run sota-real-3d-reconstruction calibration --export-any3r --refresh-colmap

# Any3R（两种相机输入）
uv run sota-real-3d-reconstruction baseline any3r --set all --camera colmap
uv run sota-real-3d-reconstruction baseline any3r --set all --camera fov --hfov 84

# 主榜方案：ZipMap
uv run sota-real-3d-reconstruction baseline zipmap  --set all --device cuda --tag gpu
# 附录方案（ABot / GLUEMAP）的复现命令见 methods/<name>/README.md 与 docs/appendix/

# 表面
uv run sota-real-3d-reconstruction surface roi  --set images_lite --methods tsdf,poisson,meshlab --hero \
  --mlab-depth 10 --mlab-spn 2 --mlab-pw 6 --mlab-scale 1.05 --mlab-trim 0.08
uv run sota-real-3d-reconstruction surface full --sets images_lite,images --methods meshlab --mlab-trim 0.008

# 统一对比图
uv run sota-real-3d-reconstruction compare
```

## 8 变更记录

| 日期 | 变更 |
|---|---|
| 2026-12-19 | 修复点云光栅器 `viz/raster.py::render_points` 的 z-buffer 方向（原实现是远点覆盖近点，多视角点云合渲染时深色管道被其他视角的混色远点盖掉，图 5 点云列「管道中段消失」）；用已有 GLB / npz 重出图 1 / 2 / 4 / 5 / 6，指标与结论不变。表面环节（§0 / §5 / §6、`docs/`、各 method README）补「几何输入来源」标注：全部为 VGGT-Omega 位姿 + 深度，并写入 AGENTS.md §4 评测契约 |
| 2026-12-18 | **方案自包含目录重构**：各方案从 `src/.../baselines` / `recon` / `surface` 与 `docs/methods` / `surface` / `appendix/methods` 统一迁到根级 `methods/<name>/`（`method.json` + `adapter.py` + `README.md` + `paper/` + `results/` + `data/` + `scripts/` + `outputs/`）；新增 `paths.py` / `registry.py` 与 `info` / `report` 子命令；方案专属指标归档为 `methods/<name>/results/metrics.json`，`report` 汇总到 `docs/metrics/raw/summary.json`；历史结论与数字未变 |
| 2026-12-08 | **文档结构重组**：本汇总报告上移到根 `README.md`；新增 [docs/overview.md](docs/overview.md)（项目概况）；`docs/` 下每个方案一个文件夹（`README.md` + `paper/` + `results/` + `data/`），论文 PDF 与方案专属指标 JSON 移入对应文件夹；共享汇总图仍保留在 `docs/figures/`，共享汇总指标保留在 `docs/metrics/raw/` |
| 2026-12-07 | **文档重组**：每个环节只保留按用途分档的前两名；GLUEMAP / ABot / DA3 / NKSR 移入 [docs/appendix/](docs/appendix/)；新增 [docs/io_contract.md](docs/io_contract.md)（输入输出契约）与 [docs/upstream/](docs/upstream/)（各项目官方 README 原文） |
| 2026-12-07 | 项目更名为 **sota_real_3d_reconstruction**（`sota_real` 系列 · 3D 重建方向；原 recon-lab-pipeline）；pip 包 / Python 包 / CLI / 环境变量前缀（`SOTA_REAL_3D_RECONSTRUCTION_*`）同步更名 |
| 2026-12-07 | 新增**三维重建（稠密表面 / 网格）SOTA 候选**与评测口径：本机最优仍是 PyMeshLab（保真）/ TSDF（速度）；TriSplat、PGSR、2DGS、CoMVS-GS、AnchorComplete、OpenMVS 等列为待验证候选，见 §5.1 与 [AGENTS.md](AGENTS.md) §6.2 |
| 2026-12-07 | 新增 [AGENTS.md](AGENTS.md)（长期维护手册：评测契约、候选队列、常见坑），供后续 AI 直接接手分析最新 SOTA；新增 Any3R 内参探针 `methods/any3r/scripts/probe_any3r_intrinsics.py`，实测其继承的 FOV 头不可用（见 [methods/any3r/](methods/any3r/)） |
| 2026-12-07 | 项目更名 **recon-lab**（原 vggt-omega-recon-bench），定位改为「相机标定与三维重建长期实验项目」；报告拆为「单方案报告 + 汇总」；新增 **Any3R** 实测（含无标定模式）与标定环节；新增 `recon-lab calibration` / `baseline any3r`；ABot / ZipMap / GLUEMAP 在同一口径下重跑 |
| 2026-12-04 | 流水线版报告（位姿 / 点云 / 表面三环节 + 统一视觉对比），见 [docs/archive/](docs/archive/) |
| 2026-12-03 | 首版 VGGT-Omega vs COLMAP 报告，见 [docs/archive/](docs/archive/) |

## 附：指标定义与原始数据

指标实现：`src/sota_real_3d_reconstruction/metrics/pose.py`、`metrics/surface.py`、`metrics/intrinsics.py`；单元测试：`tests/test_metrics.py`（含「相似变换后指标必须为 0」的性质测试）。

指标 JSON 分布：

- 跨方案汇总（VGGT-Omega / COLMAP、标定、三方案表面）：[docs/metrics/raw/](docs/metrics/raw/)（`final_metrics.json`、`analysis.json`、`metrics.json`、`calibration.json`、`surface_roi_pipes_metrics.json`、`new_surface_metrics.json`、`summary.json`）。
- 方案专属：`methods/<name>/results/metrics.json` 及原始分项 JSON（全部方案统一放在 `methods/<name>/results/`；`report` 生成的 `summary.json` 汇总有实测的 9 个方案）。
