# 相关论文与开源实现

按流水线环节列出本基准涉及的工作。PDF 在各方案文件夹的 `paper/`（版权归原作者 / 出版方，仅作阅读参考），BibTeX 在 [`references.bib`](references.bib)。

| 标记 | 含义 |
|---|---|
| 实测 | 在本项目同一批 14 / 7 张影像上本地运行并写入 [../README.md](../README.md) |
| 未实测 | 有适配代码，但因权重 / 依赖未跑通 |
| 背景 | 只作为方法原理参考 |

## 前馈多视图重建（位姿 + 稠密几何）

| 工作 | 年份 | 本基准中的角色 | PDF |
|---|---|---|---|
| **VGGT-Ω**（Wang et al.） | 2026 | 一次 forward 输出位姿 + 稠密深度；实测，本数据的**精度基准** | [VGGT-Omega_2605.15195.pdf](methods/vggt_omega/paper/VGGT-Omega_2605.15195.pdf) · [arXiv 2605.15195](https://arxiv.org/abs/2605.15195) · [代码](https://github.com/facebookresearch/vggt-omega) |
| VGGT（Wang et al.） | 2025 | VGGT-Ω 的前身，背景 | [VGGT_2503.11651.pdf](methods/vggt_omega/paper/VGGT_2503.11651.pdf) · [arXiv 2503.11651](https://arxiv.org/abs/2503.11651) |
| MapAnything（Keetha et al.） | 2025 | 同系多任务重建，未测 | [MapAnything_2509.13414.pdf](papers/MapAnything_2509.13414.pdf) · [arXiv 2509.13414](https://arxiv.org/abs/2509.13414) |
| π³（Wang et al.） | 2026 | GLUEMAP 的可选 backbone，背景 | [Pi3_2507.13347.pdf](papers/Pi3_2507.13347.pdf) · [arXiv 2507.13347](https://arxiv.org/abs/2507.13347) |
| **Any3R**（Chen et al.） | 2026 | 任意中心相机（针孔 / 鱼眼 / 全景）；实测 | [Any3R_2610.36150.pdf](methods/any3r/paper/Any3R_2610.36150.pdf) · [arXiv 2610.36150](https://arxiv.org/abs/2610.36150) · [代码](https://github.com/Jingong-Chen/Any3R) · [权重](https://huggingface.co/Jingong/Any3R) |
| **Depth Anything 3**（Lin et al.） | 2025 | 前馈深度 + 位姿，**未实测**（权重受限） | [DepthAnything3_2511.10647.pdf](appendix/methods/da3/paper/DepthAnything3_2511.10647.pdf) · [arXiv 2511.10647](https://arxiv.org/abs/2511.10647) |

## 环节一 / 二：相机位姿与点云

| 工作 | 年份 | 本基准中的角色 | 链接 |
|---|---|---|---|
| COLMAP（Schönberger & Frahm; Schönberger et al.） | 2016 / 2017 | 增量式 SfM，**14 张重建作为伪参考**；实测 | [论文](https://demuc.de/papers/schoenberger2016sfm.pdf) · [代码](https://colmap.github.io/) |
| **ZipMap**（Jin et al.） | CVPR 2026 | 线性时间状态化重建 + TTT；实测 | [ZipMap_2603.04385.pdf](methods/zipmap/paper/ZipMap_2603.04385.pdf) · [arXiv 2603.04385](https://arxiv.org/abs/2603.04385) · [代码](https://github.com/Haian-Jin/ZipMap) |
| **GLUEMAP**（Pan et al.） | CVPR 2026 | 全局 SfM × 前馈 backbone；实测（coarse_only） | [GLUEMAP_2605.26103.pdf](appendix/methods/gluemap/paper/GLUEMAP_2605.26103.pdf) · [arXiv 2605.26103](https://arxiv.org/abs/2605.26103) · [代码](https://github.com/colmap/gluemap) |
| **ABot-Recon**（AMap CV Lab） | 2026 | 12 帧局部窗口流式重建；实测 | [ABot-Recon_TechReport.pdf](appendix/methods/abot/paper/ABot-Recon_TechReport.pdf) · [代码](https://github.com/amap-cvlab/ABot-Recon) · [ModelScope](https://modelscope.cn/models/amap_cvlab/ABot-Recon) |

## 环节三：表面重建

| 工作 | 年份 | 本基准中的角色 | 链接 |
|---|---|---|---|
| Screened Poisson（Kazhdan & Hoppe） | 2013 | PyMeshLab 版**采用**；Open3D 版作对照 | [ACM TOG](https://dl.acm.org/doi/10.1145/2487228.2487237) |
| Poisson Surface Reconstruction（Kazhdan et al.） | 2006 | 上述方法的原始论文，背景 | — |
| TSDF / Volumetric fusion（Curless & Levoy） | 1996 | Open3D TSDF 的原理，实测 | — |
| MeshLab（Cignoni et al.） | 2008 | PyMeshLab 的后端，实测 | [meshlab.net](https://www.meshlab.net/) |
| RIMLS（Oztireli et al.） | 2009 | 隐式 MLS，实测后**弃用** | — |
| Neural Kernel Surface Reconstruction（Huang et al.） | SIGGRAPH 2023 | 神经隐式，**未实测** | [NKSR_2305.19590.pdf](appendix/surface/nksr/paper/NKSR_2305.19590.pdf) · [arXiv 2305.19590](https://arxiv.org/abs/2305.19590) · [代码](https://github.com/nv-tlabs/nksr) |
| Open3D（Zhou et al.） | 2018 | 渲染 / TSDF / Poisson 实现 | [arXiv 1801.09847](https://arxiv.org/abs/1801.09847) · [open3d.org](http://www.open3d.org/) |

## 三维重建（表面 / 网格）候选（2026-12 调研，均未实测）

| 工作 | 年份 | 本基准中的角色 | 链接 |
|---|---|---|---|
| **TriSplat**（Wang et al.） | 2026 | 前馈直出三角网格，稀疏 / 无位姿输入；优先验证 | [arXiv 2605.26115](https://arxiv.org/abs/2605.26115) · [代码](https://github.com/ziplab/TriSplat) · [项目页](https://lhmd.top/trisplat) |
| **PGSR**（Chen et al.） | 2024 | 平面高斯表面，GS 保真基线 | [arXiv 2406.06521](https://arxiv.org/abs/2406.06521) · [代码](https://github.com/zju3dv/PGSR) |
| **2DGS**（Huang et al.） | 2024 | 2D 高斯面片，GS 保真基线 | [arXiv 2403.17888](https://arxiv.org/abs/2403.17888) · [代码](https://github.com/hbb1/2d-gaussian-splatting) |
| CoMVS-GS | 2026 | MVS + 3DGS 联合表面 | [arXiv 2608.18413](https://arxiv.org/abs/2608.18413) |
| TopoSurfel | 2026 | Gaussian surfel 与网格闭环 | [arXiv 2608.20687](https://arxiv.org/abs/2608.20687) |
| 2D-SuGaR | 2026 | 2D 高斯 + 网格联合精修 | [arXiv 2605.00569](https://arxiv.org/abs/2605.00569) |
| AnyGS2Mesh | 2026 | 3DGS → 前馈深度 → TSDF 网格 | [arXiv 2609.03304](https://arxiv.org/abs/2609.03304) |
| **AnchorComplete**（Chen et al.） | 2026 | 部分点云补全完整场景网格 | [arXiv 2611.03228](https://arxiv.org/abs/2611.03228) · [项目页](https://wrchen530.github.io/anchor-complete/) |
| GOFish | 2026 | 全视场鱼眼 GS + 网格 | [项目页](https://3dgofish.github.io/) |
| OpenMVS | 经典 | CPU 稠密 MVS，补 COLMAP 无 CUDA 的缺口 | [代码](https://github.com/cdcseacave/openMVS) |

## 引用

```bibtex
@misc{wang2026vggtomega,
      title={VGGT-$\Omega$},
      author={Jianyuan Wang and Minghao Chen and Shangzhan Zhang and Nikita Karaev and Johannes Sch{\"o}nberger and Patrick Labatut and Piotr Bojanowski and David Novotny and Andrea Vedaldi and Christian Rupprecht},
      year={2026},
      eprint={2605.15195},
      archivePrefix={arXiv},
      url={https://arxiv.org/abs/2605.15195},
}
```

其余条目见 [references.bib](references.bib)。本基准本身的引用信息见 [CITATION.cff](../CITATION.cff)。
