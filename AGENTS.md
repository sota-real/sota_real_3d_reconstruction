# AGENTS.md — 维护手册（给下一次接手这个项目的 AI）

> **系列**：`sota_real` 系列中的 **3D 重建**方向；同系列其它仓库按技术方向命名。
>
> **这个项目是什么**：`sota_real_3d_reconstruction` 是**相机标定与三维重建的长期实验台**。它不绑定任何模型，
> 目标是持续找到并维护「**当前时间点上各维度最优**」的方案：精度、速度、显存、相机类型覆盖、点云质量、表面/网格质量与完整性、许可。
>
> **你的任务**：找到比现有基线更好的方案 → 在同一套数据与口径下实测 → 更新汇总榜单与单方案报告。
> 不做「论文数字搬运」，不写「未验证的更好」。

---

## 1 铁律

1. **所有数字必须来自本机同数据运行**（`data/images` 14 张、`data/images_lite` 7 张），不引用论文指标。
2. **跑不通就写「未实测」**，并写清卡在哪（权重 / 依赖 / 许可 / 网络）。不允许编造或用别的数据集代替。
3. **计时只计推理**：forward 前后 `torch.cuda.synchronize()`，取 3 次最小值；不含加载、预热、预处理。
   端到端封装（COLMAP / ABot / GLUEMAP）必须标注「端到端」。
4. **比较前必须对齐**：所有方法先转成 `ReconstructionResult`，用相机中心做 Umeyama 对齐，再算指标。
5. **不破坏已验证的结论**：改代码后跑 `pytest tests` 与 `sota-real-3d-reconstruction evaluate`，确认 VGGT-Omega / COLMAP 的数字没漂。
6. **不擅自改动 `data/`、`docs/archive/`**；历史报告只修链接，不改结论。
7. **表面 / 网格同样只认本机实测**：没有 GT 网格时，报「点→面、面→点、留出帧重渲染」三项；
   论文的 Chamfer / F-score 只能注明出处，不能写成本机结果。

---

## 2 项目地图

| 路径 | 职责 |
|---|---|
| `src/sota_real_3d_reconstruction/types.py` | `CameraView` / `ReconstructionResult`（所有方案的统一出口） |
| `src/sota_real_3d_reconstruction/paths.py` | 项目根 / `methods/` / `data/` / `docs/` / `outputs/` / `weights/` 路径解析（env 可覆盖） |
| `src/sota_real_3d_reconstruction/registry.py` | 发现并校验 `methods/*/method.json`、按路径加载 adapter、汇总 `results/metrics.json` |
| `src/sota_real_3d_reconstruction/baselines_common.py` | 基线公共工具（`Timer` / `prepare_sets` / `report_and_save` / `weights_path`） |
| `src/sota_real_3d_reconstruction/recon/` | RGB-D 工具（深度→点云）；VGGT-Omega / COLMAP 适配器在 `methods/{vggt_omega,colmap}/adapter.py` |
| `src/sota_real_3d_reconstruction/surface/` | 表面公共工具（`common.py`）；Poisson / TSDF / PyMeshLab 适配器在 `methods/{poisson,tsdf,meshlab}/adapter.py` |
| `methods/<name>/` | **方案自包含目录**：`method.json`（name / display_name / stage / status / license / paper / adapter）+ `adapter.py` + `README.md` + `paper/` + `results/` + `data/` + `scripts/` + `outputs/` |
| `src/sota_real_3d_reconstruction/metrics/` | 位姿 / 点云 / 表面 / 内参（标定）指标 |
| `src/sota_real_3d_reconstruction/viz/` | 光栅化、Open3D 渲染、统一对比（`unified.py::CLOUD_METHODS` 决定榜单有谁） |
| `src/sota_real_3d_reconstruction/eval/` | 缓存、指标汇总、纯推理计时、报告截图 |
| `src/sota_real_3d_reconstruction/cli/` | `sota-real-3d-reconstruction` 子命令 |
| `README.md` | **汇总报告（主文档）**：按环节的表格 + 图像对比 |
| `docs/overview.md` | 项目概况：目标 / 数据 / 硬件 / 复现 / 目录结构 |
| `docs/io_contract.md` | **输入 / 输出 / 坐标约定 / 产物路径**（新增方案必须对齐） |
| `docs/appendix/`、`docs/upstream/` | 落选索引、官方 README 原文索引（原文随方案保存在 `methods/<name>/paper/UPSTREAM.md`） |
| `docs/calibration.md` | 标定环节 |
| `docs/metrics/raw/` | 跨方案共享指标 JSON（`summary.json` 由 `report` 生成） |
| `docs/figures/` | 报告截图（`data/` `pose/` `cloud/` `surface/`） |
| `third_party/` | 第三方源码（不入库）；`weights/` 为软链接（各方案权重在 `weights/<name>`） |

命令入口：`sota-real-3d-reconstruction {info,report,reconstruct,evaluate,timing,calibration,surface,compare,baseline,report-assets}`。

---

## 3 标准流程（接入一个新方案）

```bash
# 本机主解释器（见 docs/local_setup.md）；新机器改用项目内 .venv 或 uv run
PY=${PYTHON:-.venv/bin/python}

# 0) 看现状：本机是否已有权重 / 环境
cat docs/local_setup.md; ls weights third_party

# 1) 读代码，确认三件事：输入（要不要内参）、输出（位姿/深度/点云）、许可
#    重点看：是否需要相机内参？是否 EXIF 旋转？是否输出深度还是只有点图？

# 2) 下载权重（魔搭优先；没有就走 HF）
scripts/download_weights.sh <name>          # 或在 baseline 文档里写清手动方式

# 3) 新建方法目录 methods/<name>/：
#    - method.json（填写 name / display_name / stage / status / license / paper / adapter）
#    - adapter.py：实现 run(...) 与 add_parser(sub)（如走 baseline CLI）
#    - 用 sota_real_3d_reconstruction.baselines_common 的 Timer / prepare_sets / report_and_save / weights_path
#    - report_and_save(..., intrinsics=..., extra={"preprocess_s": ...})  ← 带内参会自动进标定表

# 4) 注册 CLI：在 cli/baseline.py 的列表里加入 <name>（registry 会自动发现并加载 adapter）；加入统一对比：viz/unified.py::CLOUD_METHODS

# 5) 跑两个数据集
PYTHONPATH=src "$PY" -m sota_real_3d_reconstruction.cli.main baseline <name> --set all --device cuda

# 6) 重算标定表 + 统一对比图
PYTHONPATH=src "$PY" -m sota_real_3d_reconstruction.cli.main calibration
PYTHONPATH=src "$PY" -m sota_real_3d_reconstruction.cli.main compare

# 7) 写 methods/<name>/README.md（按 docs/io_contract.md 填清输入 / 输出），并建 paper/ results/ data/；更新根 README.md（榜单 + 两张表）、docs/README.md、docs/references.md
#    进入该环节按用途前两名 → method.json status=leaderboard；否则 status=appendix（目录仍在 methods/<name>/，只在 docs/appendix/ 留一行指针）
# 8) 归档证据：把 *_metrics_*.json 放进 methods/<name>/results/（并写/更新 results/metrics.json 汇总），新截图拷进 docs/figures/*；
#    运行 sota-real-3d-reconstruction report 生成 docs/metrics/raw/summary.json
```

**最小验证**：`pytest tests` 全绿、`sota-real-3d-reconstruction info` 能列出新方案、`report` 生成 summary.json、`evaluate` 复现 VGGT-Omega 0.29% / COLMAP 参考、`compare` 能出图。

### 接入一个表面 / 网格方案（三维重建）

```bash
# 1) 输入：优先复用 methods/<method>/outputs/cloud_<method>_<set>.npz（同一套位姿 + 点云；历史产物在 methods/<method>/outputs/report_assets/）
# 2) 输出：methods/<name>/outputs/surface_<set>_<name>_<tag>.glb + 共享 outputs/surface_roi_<tag>_metrics.json
# 3) 指标：surface_fit_stats（点→面）+ 面→点完整性 + 留出帧重渲染
# 4) 写 methods/<name>/README.md（并建 paper/ results/ data/），更新根 README.md §5 与 §6、docs/README.md；未进前两名 method.json status=appendix（目录仍在 methods/<name>/）
```

优化型方法（GS / NeRF / 神经隐式）要额外记录：位姿来源、优化迭代与总时长、训练分辨率、显存峰值；
不能只报「网格提取」的时间。

---

## 4 评测契约（判定「更好」的唯一标准）

每次实验必须报全这张表（14 张与 7 张各一份）：

| 维度 | 指标 | 备注 |
|---|---|---|
| 精度 | 中心 RMSE（% 轨迹跨度）、旋转均值、相邻 RPE 旋转/方向 | 至少两个指标同时看，禁止只挑一个 |
| 标定 | fx/fy、主点偏移、相对 COLMAP 焦距误差 | 输入型方案（如 Any3R）要写明「输入」还是「预测」 |
| 点云 | 点数、一致性中位/p90、是否带 RGB | 导出预算要写明（VGGT-Omega 默认 32 万） |
| 速度 | 纯 forward（3 次最小值）、预处理、峰值显存 | 端到端封装单独标注 |
| 覆盖范围 | 支持哪些相机模型（针孔 / 鱼眼 / 全景 / 混合） | 本数据的局限要写明 |
| 失败模式 | 在哪种输入上崩溃/漂移/退化 | 例：ABot 14 张整段漂移 |
| 许可 | 代码 + 权重 | Any3R 权重为 FAIR Noncommercial |

### 表面 / 网格（三维重建）

| 维度 | 指标 | 备注 |
|---|---|---|
| 输入来源 | 几何来自哪个上游方案（位姿 / 深度 / 点云）、哪套数据、哪份点集（全像素反投影 / 导出预算 / ROI 裁剪） | 换上游就不是同一比较；报告表格与 `methods/<name>/README.md` 必须写明（当前基线全部为 VGGT-Omega） |
| 保真 | 输入点 → 表面距离 中位 / p90（% 轨迹跨度） | 已有 `metrics/surface.py::surface_fit_stats` |
| 完整 | 表面 → 输入点距离、开放边界长度、孔洞占比 | 单侧观测看不到背面，必须分「观测覆盖区 / 生成区」报 |
| 外观 | 留出帧重渲染 PSNR / SSIM / LPIPS | 没有 GT 网格时的交叉验证；留出帧不得参与重建或优化 |
| 法线 | mesh vs 点云法线一致性 | Poisson / TSDF / NKSR 依赖一致法线；GS 看面片朝向 |
| 网格质量 | 面片数、非流形边、自交、是否水密 | 单侧观测不可能全水密；要仿真/打印时必须补全并标注 |
| 资源 | 端到端耗时（含优化/融合/提取）、峰值显存 | GS / 神经隐式必须报优化总时长，不能只报网格提取 |

**判定规则**：新方案要「更好」，必须满足

1. 至少在**一个**维度有显著优势（精度相对提升 ≥ 20%，或速度快 ≥ 2×，或覆盖了此前不支持的相机类型）；
2. 其他维度**不回退** > 10%（否则只能作为「特定场景备选」写进选型建议，不能进 §0 榜单）；
3. 两个数据集都要跑，且结论不能只在 7 张上成立（7 张数据少、Umeyama 容易退化）。

表面 / 网格的「更好」同样按上面三条：保真或完整性相对提升 ≥ 20%，或端到端耗时 ≥ 2× 更快，
且另一项不回退 > 10%。**没有 GT 时禁止把 Chamfer / F-score 写成本机结果。**

---

## 5 当前基线（2026-12-07）

| 维度 | 当前最优 | 数值 |
|---|---|---|
| 位姿精度（针孔，14 张） | VGGT-Omega | 0.29% / 0.40° / RPE 0.26° |
| 速度（14 帧 pure forward） | Any3R | 0.77 s（VGGT-Omega 1.09 s、ZipMap 1.26 s） |
| 相机类型覆盖 | Any3R | 针孔 ~ 360° 全景，一套权重 |
| 点云密度 | ZipMap | 2,538,200 |
| 稠密表面（保真，离线） | PyMeshLab Screened Poisson | ROI 0.01% / p90 0.07%，380k 面，292 s（CPU） |
| 稠密表面（速度 / 增量） | Open3D TSDF | ROI 0.04% / 0.09%，0.35 s |
| 网格完整性（单侧补全） | **尚无基线** | 现有方法只重建可见面；候选见 §6.2 |
| 标定 | COLMAP BA | VGGT-Omega 预测 fx 差 +0.25% |

不要覆盖这张表的历史结论，只在有新证据时修改，并在 `README.md §8 变更记录` 写一行。

---

## 6 候选队列（**全部待验证**）

### 6.1 位姿 / 点云 / 标定（2026-11 / 12 调研）

按「与本项目缺口的相关度」排序。接入前先读论文确认输入输出与许可。

| 候选 | 时间 / 出处 | 为什么可能更好 | 风险 / 要先确认 |
|---|---|---|---|
| **π⁴** | arXiv [2611.23144](https://arxiv.org/abs/2611.23144)，2026-11 | 0.5B 统一模型：稠密几何 + 位姿 + **公制尺度** + 跟踪；自称几何评测平均排名第一 | 任务是 4D/动态场景，静态工业场景未必更强；权重与许可见论文 |
| **Kosmo-GFM** | arXiv [2611.16840](https://arxiv.org/abs/2611.16840)，2026-11 | 「生产就绪」的几何基础模型：输出相机/深度/匹配，**相机参数可选输入**——正好覆盖 Any3R「必须给内参」的短板 | 是否开源 / 权重是否可得；商业授权 |
| **VGGT-μ** | arXiv [2611.36151](https://arxiv.org/abs/2611.36151)，2026-11 | 120M 轻量循环位姿回归，自称在 pose 基准比肩 VGGT-Ω，可扩展到数千张、输出公制位姿与信息矩阵 | **不出深度 / 点云**，只能补「位姿 + 长序列 + 速度」维度 |
| **MEOW** | arXiv [2609.35658](https://arxiv.org/abs/2609.35658)，2026-09 | 混合相机前馈重建，**只吃图像、不收相机类型标签** → 若成立可直接替代 Any3R 的标定依赖 | 代码/权重是否放出；指标是否可复现 |
| **Wid3R** | arXiv [2602.05321](https://arxiv.org/abs/2602.05321)，ECCV 2026 | 宽视场 + camera model token，首个支持 360° 的多帧前馈 | Any3R 论文认为它只支持部分相机模型、光线信息注入偏晚；对针孔未必有提升 |
| **DA3** | arXiv [2511.10647](https://arxiv.org/abs/2511.10647)，2025-11 | 前馈深度 + 位姿，与 VGGT-Omega 同代但训练不同 → 可作独立佐证 | 权重未下完（见 `methods/da3/README.md`） |
| **Trust3R** | arXiv（2605 系列），2026 | 逐点不确定性头 → 改善点云裁剪与置信度阈值 | 只加头，不提升精度 |
| MapAnything / π³ | 2509.13414 / 2507.13347 | 同系替代路线，π³ 的位置编码与排列等变性可作为 VGGT-Omega 的对照 | 需要重新接适配器 |

**附加实验建议**（不是模型，但影响所有结论）：

- 「旋转照片会静默毁掉多视图基础模型」（arXiv [2611.31478](https://arxiv.org/abs/2611.31478)，3DV 2026）：
  我们的适配器统一**不做 EXIF 旋转**，应补一个「原图 / EXIF 旋转后」的对照，确认结论不依赖这个选择。

### 6.2 三维重建（稠密表面 / 网格）

**先按目标分档，不要混在一起比**：

- **保真**：贴合可见观测的网格 → 本机当前最优 PyMeshLab Screened Poisson。
- **速度 / 增量**：秒级融合 → 本机当前最优 Open3D TSDF。
- **完整性**：补全背面 / 大洞 → **本机尚无基线**（候选 AnchorComplete）。
- **前馈直出网格**：一次 forward 出 mesh → **本机尚无基线**（候选 TriSplat）。

| 候选 | 时间 / 出处 | 路线 / 为什么可能更好 | 接入前提 / 风险 |
|---|---|---|---|
| **TriSplat** | arXiv [2605.26115](https://arxiv.org/abs/2605.26115)，2026-05；[代码](https://github.com/ziplab/TriSplat) | 前馈、稀疏/无位姿输入，直接输出带朝向的三角网格，跳过 TSDF / Marching Cubes；论文称几何比 Gaussian 前馈基线更可信 | 权重 / 许可待查；工业弱纹理、反光、场景尺度未验证；输出需转成统一结果再评 |
| **PGSR** | arXiv [2406.06521](https://arxiv.org/abs/2406.06521)，2024；[代码](https://github.com/zju3dv/PGSR) | 平面高斯 + 几何约束，保真度高、可出网格；GS 表面方法的常用强基线 | 需要位姿 + 逐场景优化（分钟级）；薄结构 / 反光可能过平滑；许可待查 |
| **2DGS** | arXiv [2403.17888](https://arxiv.org/abs/2403.17888)，2024；[代码](https://github.com/hbb1/2d-gaussian-splatting) | 2D 高斯面片，几何比 3DGS 更接近真实表面；作物表型评测中仅次于 GGGS | 同 PGSR：需位姿 + 优化；无纹理墙面可能退化 |
| **CoMVS-GS** | arXiv [2608.18413](https://arxiv.org/abs/2608.18413)，2026-08 | MVS 深度 + 3DGS 联合，论文报 DTU Chamfer 0.48，优于 PGSR / OpenMVS | 需要可靠 MVS 深度与位姿；优化型；代码状态待查 |
| **TopoSurfel** | arXiv [2608.20687](https://arxiv.org/abs/2608.20687)，2026-08 | Gaussian surfel 与网格闭环，加全局几何约束 | 代码 / 权重待查；优化型；弱纹理未验证 |
| **2D-SuGaR** | arXiv [2605.00569](https://arxiv.org/abs/2605.00569)，2026-05 | 2D 高斯 + 网格联合精修，论文报 DTU CD 0.67 | 优化型；代码状态待查 |
| **AnyGS2Mesh** | arXiv [2609.03304](https://arxiv.org/abs/2609.03304)，2026-09 | 从 3DGS 前馈提深度 → TSDF → Marching Cubes，近实时 | 依赖已有 3DGS 与位姿；代码「接收后公开」；需先跑通 3DGS |
| **AnchorComplete** | arXiv [2611.03228](https://arxiv.org/abs/2611.03228)，2026-11；[项目页](https://wrchen530.github.io/anchor-complete/) | 从**部分点云**补全完整场景网格，正对「单侧观测 + 大洞」 | 生成式补全可能编造未见结构；依赖 TRELLIS.2 生态；必须分开评「观测面 / 生成面」 |
| **GOFish** | [项目页](https://3dgofish.github.io/)，2026 | 全视场鱼眼 GS + 网格，FIORD / ScanNet++ 网格 F-score 最高 | 只在鱼眼 / 全景路线相关；代码 / 权重待查 |
| **OpenMVS** | [代码](https://github.com/cdcseacave/openMVS)，经典 MVS | CPU 稠密 MVS，补上本机 COLMAP `patch_match_stereo` 无 CUDA 的缺口 | 依赖 COLMAP 位姿 / 稀疏点；弱纹理 / 反光不如学习型；输出点云后仍需 Poisson / TSDF |
| **NKSR** | arXiv [2305.19590](https://arxiv.org/abs/2305.19590)，2023 | 学习型核表面，抗噪、可补洞 | wheel 源不可达，已阻塞（见 `methods/nksr/README.md`） |

**先做哪个**（按与现有管线的接口成本排序）：

1. **TriSplat**：前馈直出网格，最接近现有 forward 计时口径；
2. **PGSR / 2DGS**：有开源代码，先建立 GS 表面基线；
3. **OpenMVS**：CPU 可跑，补经典 MVS 空缺；
4. **AnchorComplete**：单侧观测完整性的唯一候选，生成风险最高，最后做。

---

## 7 常见坑

| 坑 | 说明 |
|---|---|
| 内参输入 vs 输出 | Any3R **必须给光线场**（不给就按 360° 全景读）；它继承的 FOV 头实测输出 39.7°，真值 63.9°，**不能当内参用**。见 `methods/any3r/README.md` |
| 尺度未知 | 所有前馈方法只恢复相似变换；不要拿「米」去比。需要公制时用 COLMAP 约束或标定尺 |
| Umeyama 退化 | 帧数少或相机近似共线时对齐会「翻转」（3 帧时旋转误差会突然变 170°+）。至少 7 帧，别用 3 帧下结论 |
| COLMAP 小样本退化 | 7 张时 3 次里有 1 次退化到 34%（Cholesky 失败），不能当真值 |
| 点云导出预算 | VGGT-Omega 默认 32 万点是为了 GLB / 交互；比密度时要写明是全像素还是导出预算 |
| 单侧观测 | 任何方法都看不到背面；补全 / 生成出来的面不是观测证据。报告必须区分「观测覆盖区」与「生成区」 |
| 表面法线 | Poisson / TSDF / NKSR 依赖一致法线；法线翻面会封壳或穿孔。要写 normal 估计方式（k、朝向） |
| 网格指标无 GT | 本机没有真值网格，不能报 Chamfer / F-score；只能报点→面、面→点、留出帧重渲染 |
| GS / 神经隐式计时 | 必须报「位姿来源 + 优化时长 + 显存」；只报网格提取时间会误导 |
| 分辨率混比 | TSDF voxel、Poisson depth、GS 训练分辨率不同，面数 / 点数不可直接比 |
| 水密性 | 单侧观测的网格必然开放；要仿真 / 3D 打印需补全，并标注哪些面是生成的 |
| 显存 | Any3R 14 帧 512 峰值 7.75 GB；帧数翻倍前先看显存 |
| 预处理口径 | 各方案预处理差异很大（Any3R 5.85 s vs VGGT-Omega 3.04 s），必须分开报 |
| 许可 | Any3R 权重 FAIR Noncommercial；商用前逐项确认 |

---

## 8 交付物 checklist

- [ ] `methods/<name>/method.json` + `methods/<name>/adapter.py`（`cli/baseline.py` 注册如走 CLI + `viz/unified.py` 加入榜单）
- [ ] `methods/<name>/outputs/cloud_<name>_<set>.npz`（含内参则自动进标定表；历史归档在 `methods/<name>/outputs/report_assets/`）
- [ ] `methods/<name>/README.md` + `paper/` + `results/` + `data/`（定位 / 方法 / 实测表 / 图 / 优缺点 / 适用 / 复现 / 已知问题）
- [ ] 表面方案同上 `methods/<name>/README.md` + `paper/` + `results/` + `data/`（输入点云 / 位姿来源、参数、保真 / 完整 / 外观、耗时、网格质量、局限）
- [ ] `methods/<name>/outputs/surface_<set>_<name>_<tag>.glb` + 指标 JSON；截图进 `docs/figures/surface/`
- [ ] 留出帧清单 + 重渲染脚本（无 GT 的交叉验证）
- [ ] 根 `README.md`：§0 榜单（若进榜）、§3/§4/§5 表格、§6 选型建议、§8 变更记录
- [ ] `docs/README.md` 方案表 + `docs/references.md` / `references.bib`
- [ ] 方案 `methods/<name>/results/*.json` + `metrics.json`（共享 `docs/metrics/raw/summary.json` 由 `report` 生成）、`docs/figures/*` 证据
- [ ] `pytest tests` 通过；`sota-real-3d-reconstruction info` 列出方案；`evaluate` 复现历史数字

---

## 9 维护节奏与触发条件

- **有新工作出现时**：搜 `arXiv cs.CV` 近 30 天的 3D reconstruction / geometry foundation model / surface reconstruction / mesh extraction / 3DGS；优先看「能在本机跑」的。
- **每月**：重跑一次 `evaluate` + `compare`，确认环境/依赖升级没有让结论漂移（记录到 §8）。
- **每季度**：回看本文件 §6 候选队列，删掉已证伪的，补上新的。
- **不要**为了「有新东西」而降低评测标准；没有明确优势的模型只进候选队列，不进榜单。

---

## 10 决策记录

| 日期 | 决策 | 理由 |
|---|---|---|
| 2026-12-18 | 方案改为根级自包含目录 `methods/<name>/`（`method.json` + `adapter.py` + `README.md` + `paper/` + `results/` + `data/`），新增 `paths.py` / `registry.py` 与 `info` / `report` 子命令 | 增删方案只需增删一个目录；方案专属指标统一汇总到 `results/metrics.json`；历史结论与数字不变 |
| 2026-12-07 | 项目定为 **sota_real_3d_reconstruction**（`sota_real` 系列 · 3D 重建方向；原 recon-lab-pipeline） | 流水线命名太泛，改用 `sota_real_<技术方向>` 区分；CLI、包名、环境变量同步更名 |
| 2026-12-07 | 报告拆为「单方案 + 汇总」 | 避免绑定单一模型，便于长期维护 |
| 2026-12-07 | Any3R 记为「范围最优、精度次优」 | 针孔 5.12% vs VGGT-Omega 0.29%；但唯一覆盖鱼眼/全景 |
| 2026-12-07 | ABot-Recon 不进推荐路径 | 14 张连续段稳定漂移 29% / 71° |
| 2026-12-07 | RIMLS 弃用 | p90 1.08%，表面破碎 |
| 2026-12-07 | COLMAP 只作稀疏参考 | 本机 wheel 无 CUDA，稠密 MVS 不可用 |
| 2026-12-07 | 三维重建按「保真 / 速度 / 完整性 / 前馈直出」四档维护 | 单一指标会误导：PyMeshLab 保真最好但 292 s，TSDF 0.35 s，完整性尚无基线 |
| 2026-12-07 | GS / 神经隐式只进候选，不进榜单 | 未在本机跑通，且需逐场景优化，计时口径与 forward 不可直接比 |
| 2026-12-07 | OpenMVS 列入 3D 重建候选 | 本机 COLMAP 稠密 MVS 无 CUDA；OpenMVS 是 CPU 路线，可直接补缺口 |
