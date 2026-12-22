# 项目概况 — sota_real_3d_reconstruction

> 本页说明**这个项目是什么、数据从哪来、怎么复现、目录怎么组织**。
> 当前结论、完整榜单与图像证据在根目录汇总报告：[../README.md](../README.md)。

## 1 定位

`sota_real` 系列中的 **3D 重建**方向，也是相机标定与三维重建的长期实验台。
它不绑定任何模型，目标是持续维护「**当前时间点上各维度最优**」的方案：精度、速度、显存、相机类型覆盖、点云质量、表面 / 网格质量与完整性、许可。

主线：`图像 → 相机标定 → 相机位姿 → 点云 → 稠密表面`。

## 2 数据

| 数据集 | 帧数 | 说明 |
|---|---|---|
| `data/images` | 14 | 6220×4141，工业机房 / 管廊；弱纹理 + 重复纹理 + 强反光管道 |
| `data/images_lite` | 7 | 固定 7 帧白名单（首段 3 帧 + 中后段 4 帧），由 `scripts/make_lite.py` 生成 |

仓库内置最小评测集：`data/images`（14 张）随仓库提交；`data/images_lite`（7 帧）由
`scripts/make_lite.py` 按固定帧白名单从 `data/images` 生成。输入图预览见
[docs/figures/data/images_inputs.jpg](figures/data/images_inputs.jpg)。

## 3 硬件与软件

Intel i9-14900KF（32 线程）+ RTX 3090 24 GB；Python 3.12；torch 2.15 + cu132；COLMAP 3.12.6（无 CUDA）。
本机权重 / 环境 / 网络限制见 [local_setup.md](local_setup.md)。

## 4 计时与指标口径

- **计时**：只计推理（forward），CUDA 前后 `torch.cuda.synchronize()`，取 3 次最小值；不含加载、预热、预处理。端到端封装（COLMAP / ABot / GLUEMAP）单独标注。
- **参考**：没有激光 / 标定真值，以 14 张 COLMAP 重建作为伪参考（14/14 注册，平均重投影 0.573 px）。
- **对齐**：所有方法先转成 `CameraView` / `ReconstructionResult`，再用相机中心做 Umeyama 相似变换对齐。
- **指标**：中心 RMSE（% 轨迹跨度）、旋转均值、相邻帧 RPE、点云一致性、点→表面距离、焦距误差。

完整定义与表格见 [../README.md §1](../README.md)。

## 5 流水线与统一对象

```
data/<set>/*.JPG
   │
   ├─► 相机标定 ── COLMAP BA（参考）· VGGT-Omega（预测）· Any3R（内参输入）
   ├─► 相机位姿 ── VGGT-Omega · ZipMap · Any3R · COLMAP
   ├─► 点云 ────── 深度反投影 / 稀疏三角化 / 世界点
   ├─► 稠密表面 ── 输入 VGGT-Omega 位姿 + 深度 → PyMeshLab Screened Poisson · Open3D Poisson · TSDF
   └─► 评估 ────── Umeyama 对齐 · 位姿 / 点云 / 点→面指标 · 统一对比图 · GLB
```

所有方案统一转换为 `ReconstructionResult`（位姿 + 内参 + 深度 + 点云 + 颜色），再使用同一套指标与渲染。
外参为 world→camera（OpenCV 约定），内参对应原图像素，尺度为相似变换（非米制）。完整约定见 [io_contract.md](io_contract.md)。

## 6 目录结构

```
sota_real_3d_reconstruction/
├── README.md                 # 汇总报告（先看这个）
├── AGENTS.md                 # 维护手册 / 评测契约 / 候选队列
├── methods/<name>/           # 每个方案一个自包含文件夹（主榜与附录统一在这里）
│   ├── method.json           # 元数据：name / display_name / stage / status / license
│   ├── adapter.py            # 适配器（统一 run(...) 接口）
│   ├── README.md             # 方法、实测、优缺点、适用、复现
│   ├── paper/                # 论文 PDF、出处与上游 README 原文（UPSTREAM.md）
│   ├── results/              # 该方案的指标 JSON（metrics.json + 原始分项）
│   ├── data/                 # 输入与产物路径说明
│   ├── scripts/              # 方案专属脚本（如有）
│   └── outputs/              # 运行产物（gitignore）
├── docs/
│   ├── overview.md           # 本页：项目概况
│   ├── io_contract.md        # 输入 / 输出 / 坐标约定 / 产物路径
│   ├── local_setup.md        # 本机权重 / 环境 / 网络限制
│   ├── calibration.md        # 标定环节对比
│   ├── baselines.md          # 接入新方案的依赖与环境
│   ├── references.md/.bib    # 引用
│   ├── appendix/             # 落选 / 未实测方案索引
│   ├── upstream/             # 上游 README 原文索引（原文随方案在 methods/<name>/paper/UPSTREAM.md）
│   ├── figures/              # 共享汇总图（data / pose / cloud / surface）
│   ├── metrics/raw/          # 跨方案共享指标 JSON + summary.json
│   ├── papers/               # 未归属单一方案的背景论文
│   └── archive/              # 历史版本报告
├── data/images/              # 固定评测数据（14 张，入库；lite 抽帧生成）
├── src/sota_real_3d_reconstruction/  # 共享代码（paths / registry / metrics / viz / cli）
├── tests/
├── scripts/                  # 共享脚本（make_lite / download_weights）
└── outputs/  weights/  third_party/   # 共享运行产物 / 权重 / 第三方源码（不入库）
```

每个方案文件夹自包含 `method.json + adapter.py + README.md + paper/ + results/ + data/`：
**论文、中间结果（指标 JSON）、数据（输入与产物说明）、代码**都在同一处，新增 / 删除方案只需增删 `methods/<name>/`，便于 AI 直接接手分析。

## 7 复现入口

```bash
uv sync --extra all
export SOTA_REAL_3D_RECONSTRUCTION_WEIGHTS=$PWD/weights
scripts/download_weights.sh all

uv run sota-real-3d-reconstruction evaluate --device cuda --json outputs/metrics.json
uv run sota-real-3d-reconstruction timing
uv run sota-real-3d-reconstruction calibration
uv run sota-real-3d-reconstruction compare
uv run sota-real-3d-reconstruction surface roi --set images_lite --methods meshlab,poisson,tsdf --hero
uv run python -m pytest tests -q
```

提交前的完整检查与「接入新方案」流程见 [../AGENTS.md](../AGENTS.md) §3。

## 8 相关文档

| 想了解 | 读这份 |
|---|---|
| 当前哪个方案最好、各环节怎么选 | [../README.md](../README.md) |
| 输入 / 输出 / 坐标约定 / 产物路径 | [io_contract.md](io_contract.md) |
| 某个方案的做法、实测、局限 | [../methods/](../methods/) |
| 落选 / 未实测方案 | [appendix/](appendix/) |
| 上游项目官方 README 原文 | [upstream/](upstream/) |
| 怎么继续找更好的方案（交给 AI） | [../AGENTS.md](../AGENTS.md) |
| 历史版本报告 | [archive/](archive/) |

## 9 许可

本项目代码 MIT（[../LICENSE](../LICENSE)）。第三方代码与权重遵循各自许可（Any3R 权重为 FAIR Noncommercial）；
`methods/*/paper/` 论文 PDF 版权归原作者 / 出版方。
