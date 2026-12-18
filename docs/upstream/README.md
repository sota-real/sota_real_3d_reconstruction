# 上游项目 README 汇总

各方案的上游**官方 README 原文**随方案存放在 `methods/<name>/paper/UPSTREAM.md`，方便离线查阅「作者怎么写输入输出、怎么装、怎么跑」；本页只做索引。
文件均为**逐字复制**，未改写；其中的相对图片 / 脚本路径指向上游仓库，在本仓库内不一定能打开。

| 项目 | 本地原文 | 上游仓库 | 权重 | 许可 |
|---|---|---|---|---|
| VGGT-Omega | [../../methods/vggt_omega/paper/UPSTREAM.md](../../methods/vggt_omega/paper/UPSTREAM.md) | <https://github.com/facebookresearch/vggt-omega> | `vggt_omega_1b_512.pt` 4.3 GB | 研究用途限制（见上游 MODEL_LICENSE） |
| Any3R | [../../methods/any3r/paper/UPSTREAM.md](../../methods/any3r/paper/UPSTREAM.md) | <https://github.com/Jingong-Chen/Any3R> | `Jingong/Any3R` 4.58 GB | 代码 MIT，**权重 FAIR Noncommercial** |
| ZipMap | [../../methods/zipmap/paper/UPSTREAM.md](../../methods/zipmap/paper/UPSTREAM.md) | <https://github.com/Haian-Jin/ZipMap> | `coast01/ZipMap` 5.47 GB | 见上游 LICENSE |
| GLUEMAP | [../../methods/gluemap/paper/UPSTREAM.md](../../methods/gluemap/paper/UPSTREAM.md) | <https://github.com/colmap/gluemap> | Pi3 / SALAD / VGGSfM 等 backbone | 见上游 |
| ABot-Recon | [../../methods/abot/paper/UPSTREAM.md](../../methods/abot/paper/UPSTREAM.md) | <https://github.com/amap-cvlab/ABot-Recon> | `amap_cvlab/ABot-Recon` 3.8 GB | 见上游 MODEL_LICENSE |
| Depth Anything 3 | [../../methods/da3/paper/UPSTREAM.md](../../methods/da3/paper/UPSTREAM.md) | <https://github.com/ByteDance-Seed/Depth-Anything-3> | `depth-anything/DA3-LARGE` 1.64 GB | 见上游 |
| NKSR | [../../methods/nksr/paper/UPSTREAM.md](../../methods/nksr/paper/UPSTREAM.md) | <https://github.com/nv-tlabs/nksr> | 随包发布 | 见上游 |
| COLMAP | [../../methods/colmap/paper/UPSTREAM.md](../../methods/colmap/paper/UPSTREAM.md) | <https://github.com/colmap/colmap> | 无 | BSD |

> **表面重建**：本项目用的是两个库，而不是独立论文仓库，因此不复制 README：
> PyMeshLab <https://github.com/cnr-isti-vclab/PyMeshLab>、Open3D <https://github.com/isl-org/Open3D>。
> 具体管线与参数见 [../../methods/meshlab/README.md](../../methods/meshlab/README.md) 与 [../../methods/tsdf/README.md](../../methods/tsdf/README.md)。

## 与本项目的关系

- **原文**（各方案 `paper/UPSTREAM.md`）说明上游怎么用；**本项目的实测与结论**在 [../../methods/](../../methods/) 与 [../../README.md](../../README.md)。
- 输入 / 输出的统一口径见 [../io_contract.md](../io_contract.md)。
- 本机 clone / 权重路径与安装差异见 [../baselines.md](../baselines.md) 与 [../local_setup.md](../local_setup.md)。
