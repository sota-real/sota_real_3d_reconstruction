# 文档索引

`sota_real_3d_reconstruction` 是 **sota_real 系列**的 **3D 重建**方向，也是相机标定与三维重建的长期实验项目。
根目录 [README.md](../README.md) 是**汇总报告**；方案都在根级 [methods/](../methods/)（每个方案一个自包含文件夹），本目录放跨方案共享文档。

## 怎么读

| 想了解 | 读这份 |
|---|---|
| **当前哪个方案最好、各环节怎么选** | [../README.md](../README.md) ← 先看这个 |
| **项目目标 / 数据 / 复现 / 目录结构** | [overview.md](overview.md) |
| **输入 / 输出 / 坐标约定 / 产物路径** | [io_contract.md](io_contract.md) |
| **怎么继续找更好的方案（交给 AI）** | [../AGENTS.md](../AGENTS.md) |
| 某个方案的做法、实测、局限 | [../methods/](../methods/)（全部方案；落选索引见 [appendix/](appendix/)） |
| 上游项目官方 README 原文 | [upstream/](upstream/) |
| 落选 / 未实测方案 | [appendix/](appendix/) |
| 相机标定（内参）对比 | [calibration.md](calibration.md) |
| 怎么接入一个新方案 / 装第三方环境 | [baselines.md](baselines.md) |
| 相关论文与 BibTeX | [references.md](references.md) · [references.bib](references.bib) |
| 本机已有的权重 / 环境 / 网络限制 | [local_setup.md](local_setup.md) |
| 历史版本报告（2026-12-03 / 12-04） | [archive/](archive/) |

## 方案文件夹结构

每个方案都在根级 `methods/<name>/`，自包含以下内容：

```
methods/<name>/
├── method.json   # 元数据（name / display_name / stage / status / license）
├── adapter.py    # 适配器（统一 run(...) 接口）
├── README.md     # 方法 / 实测 / 优缺点 / 适用 / 复现
├── paper/        # 论文 PDF、出处与上游 README 原文（UPSTREAM.md）
├── results/      # 该方案的指标 JSON（metrics.json + 原始分项）
├── data/         # 输入与产物路径说明
├── scripts/      # 方案专属脚本（如有）
└── outputs/      # 运行产物（gitignore）
```

主榜 / 落选由 `method.json` 的 `status`（`leaderboard` / `candidate` / `appendix`）与 `stage`（`recon` / `surface`）标注；表面方案与落选 / 未实测方案不再另建目录，统一放在 `methods/<name>/`。落选索引见 [appendix/README.md](appendix/README.md)。

## 进主榜的方案

### 相机标定 / 位姿 / 点云

| 方案 | 类别 | 进入主榜理由 | 报告 |
|---|---|---|---|
| VGGT-Omega | 前馈（位姿 + 内参 + 稠密深度） | 位姿精度第一、标定预测第二 | [../methods/vggt_omega/](../methods/vggt_omega/) |
| ZipMap | 前馈 + 测试时训练（流式） | 位姿精度第二、点云密度第一 | [../methods/zipmap/](../methods/zipmap/) |
| Any3R | 前馈（任意中心相机，内参为输入） | 速度第一、唯一覆盖鱼眼 / 全景 | [../methods/any3r/](../methods/any3r/) |
| COLMAP | 增量式 SfM（经典） | 伪参考 + 内参 / 畸变基准 | [../methods/colmap/](../methods/colmap/) |

### 表面重建

| 方案 | 类别 | 进入主榜理由 | 报告 |
|---|---|---|---|
| PyMeshLab Screened Poisson | 隐式（Poisson），MeshLab 2025.7 | 保真第一 | [../methods/meshlab/](../methods/meshlab/) |
| Open3D Poisson | 隐式（Poisson） | 保真第二、快速预览 | [../methods/poisson/](../methods/poisson/) |
| TSDF（Uniform / VoxelBlockGrid） | 体素融合 | 速度第一（0.35 s） | [../methods/tsdf/](../methods/tsdf/) |

> 三个方案的几何输入均为 **VGGT-Omega**（`images_lite` 7 张的预测位姿 + 深度），比的是表面算法本身。

### 附录与上游

- 落选 / 未实测：[appendix/README.md](appendix/README.md)（GLUEMAP、ABot-Recon、DA3、NKSR）
- 官方 README 原文：[upstream/README.md](upstream/README.md)（VGGT-Omega、Any3R、ZipMap、GLUEMAP、ABot、DA3、NKSR、COLMAP）
- 三维重建候选（2026-12，未实测）：TriSplat、PGSR / 2DGS、CoMVS-GS、TopoSurfel、AnchorComplete、OpenMVS、GOFish
  → 见 [../README.md §5.1](../README.md) 与 [../AGENTS.md](../AGENTS.md) §6.2

## 图与数据

- 共享汇总图：[figures/](figures/)（`data/` 原始输入、`pose/` 轨迹与对齐、`cloud/` 点云、`surface/` 表面）
- 跨方案共享指标 JSON：[metrics/raw/](metrics/raw/)；方案专属指标在各自 `results/`
- 背景论文 PDF：[papers/](papers/)；方案论文在各自 `paper/`

## 术语

- **伪参考**：没有激光 / 标定真值，以 14 张 COLMAP 重建作为参考，所有误差相对它计算。
- **相似变换**：各方法只恢复到「旋转 + 平移 + 尺度」，比较前统一做 Umeyama 对齐。
- **推理时间**：只计 forward（CUDA 前后同步，取 3 次最小值），不含加载、预热、预处理。
