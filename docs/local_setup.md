# 本机环境与已有资源

> 记录**这台机器**上已存在的权重、环境与网络限制，避免重复下载；换机器请按 [README](../README.md) 的标准流程安装。

## 已就绪

| 资源 | 位置 | 说明 |
|---|---|---|
| **Any3R 权重** | `/home/hrzn/D/models/pipline_3D/Any3R`（4.58 GB） | `weights/Any3R` 软链到这里；`download.sh` 可续传 |
| VGGT-Omega 权重 | `/home/hrzn/D/models/pipline_3D/VGGT-Omega/vggt_omega_1b_512.pt` | `weights/vggt-omega/` 软链 |
| ZipMap 权重 | `.../a_model_down/vggt_omega/baselines/weights/zipmap` | `weights/zipmap` 软链；源码已 clone 到 `third_party/zipmap` |
| ABot-Recon 权重 | `.../baselines/weights/abot-recon`（safetensors 3.8 GB） | `weights/abot-recon` 软链；包在 `third_party/abot-recon` |
| GLUEMAP 输出 | `.../a_model_down/vggt_omega/outputs/gluemap_refined_{images,images_lite}/coarse_triangulated` | 已评估，未在本项目重跑 |
| DA3 环境 | `/tmp/da3_env`（`depth-anything-3==0.1.1`） | 权重只有 4.4 MB 残缺文件，未完成下载 |
| NKSR 环境 | `/tmp/nksr_env`（Python 3.10 + torch 2.0.0+cu118） | `nksr` 未装（S3 超时） |
| 主解释器 | `.../a_model_down/vggt_omega/.venv/bin/python`（torch 2.15 + cu132） | 本项目所有实测都是它跑的 |

## 环境变量（直接复用已有权重）

```bash
export SOTA_REAL_3D_RECONSTRUCTION_WEIGHTS=/home/hrzn/D/a_project/sota-real/sota_real_3d_reconstruction/weights
# 或者指向旧目录：
# export SOTA_REAL_3D_RECONSTRUCTION_WEIGHTS=/home/hrzn/D/models/a_model_down/vggt_omega/baselines/weights
export SOTA_REAL_3D_RECONSTRUCTION_VGGT_CKPT=/home/hrzn/D/models/pipline_3D/VGGT-Omega/vggt_omega_1b_512.pt
export SOTA_REAL_3D_RECONSTRUCTION_ABOT_RECON_DIR=/home/hrzn/D/a_project/sota-real/sota_real_3d_reconstruction/third_party/abot-recon
```

## 网络

- **魔搭（ModelScope）**：可达且快，VGGT-Omega / ABot-Recon 走魔搭；**Any3R 暂无镜像**（404）。
- **HuggingFace**：直连可用；`hf-mirror.com` 可用但单连接约 1 MB/min（DA3 1.64 GB 未完成）。
- **PyPI / uv**：默认源可用，建议 `export UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple`。
- **PyTorch cu118**：官方源 / 清华 / 阿里不可用；交大镜像 `https://s3.jcloud.sjtu.edu.cn/.../pytorch-wheels/cu118` 可用。
- **NKSR wheel**：`nksr.s3.ap-northeast-1.amazonaws.com` 超时。
- **arXiv**：可达（各方案 `methods/<name>/paper/` 与 `docs/papers/` 共 10 篇 PDF）。

## 硬件

Intel i9-14900KF（32 线程）+ RTX 3090 24 GB。Any3R 14 帧 512 的峰值显存 7.75 GB，是当前最吃显存的方案。

## COLMAP 稠密

`pycolmap 4.2.1` 的 wheel 与 apt 的 `colmap 3.12.6` 都不带 CUDA（`pycolmap.has_cuda == False`），
`patch_match_stereo` 无法运行，因此本项目只能给 COLMAP 稀疏点。
