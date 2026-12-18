# 基线方案接入指南

每个方案一个自包含目录 `methods/<name>/`（`method.json` + `adapter.py`），适配器统一输出 `ReconstructionResult`，再走同一套指标与渲染。
入口：`sota-real-3d-reconstruction baseline <method> ...`；`sota-real-3d-reconstruction info` 列出已发现的方案。权重统一放 `$SOTA_REAL_3D_RECONSTRUCTION_WEIGHTS`（默认 `weights/<name>`，可软链接到已有目录）。

| 方案 | 源码引入方式 | 权重 | 独立环境 | 本机状态 |
|---|---|---|---|---|
| [Any3R](#any3r) | clone 到 `third_party/Any3R`，直接 import | HF `Jingong/Any3R` 4.58 GB | 否（主环境） | ✅ 实测 |
| [ZipMap](#zipmap) | clone 到 `third_party/zipmap` | HF `coast01/ZipMap` 5.47 GB | 否（主环境） | ✅ 实测 |
| [ABot-Recon](#abot-recon) | clone 到 `third_party/abot-recon` | ModelScope `amap_cvlab/ABot-Recon` 3.8 GB | 否（主环境） | ✅ 实测 |
| [GLUEMAP](#gluemap) | 自己的仓库 + 环境（Ceres / pybind11） | Pi3 / SALAD 等 backbone | **是** | ✅ 实测（coarse） |
| [DA3](#da3) | PyPI `depth-anything-3` | HF `depth-anything/DA3-LARGE` 1.64 GB | **是**（依赖冲突） | ⏳ 权重未到位 |
| [NKSR](#nksr) | 无 PyPI 包，S3 wheel | 无 | **是**（torch 2.0） | ❌ wheel 源不可达 |

源码目录可用环境变量 `SOTA_REAL_3D_RECONSTRUCTION_<NAME>_DIR` 指定（name 中的 `-` 换成 `_`，如 `SOTA_REAL_3D_RECONSTRUCTION_ABOT_RECON_DIR`），
否则在 `third_party/<name>` 下查找。所有方案跑完都会写 `methods/<method>/outputs/cloud_<method>_<set>[_tag].npz`
（含点云、相机中心，可能含内参；旧报告产物归档在 `methods/<method>/outputs/report_assets/`），
`sota-real-3d-reconstruction compare` 与 `sota-real-3d-reconstruction calibration` 会自动纳入。

---

## Any3R

论文：[arXiv 2610.36150](https://arxiv.org/abs/2610.36150) · 代码：<https://github.com/Jingong-Chen/Any3R> · 权重：<https://huggingface.co/Jingong/Any3R>

```bash
git clone --depth 1 https://github.com/Jingong-Chen/Any3R.git third_party/Any3R
scripts/download_weights.sh any3r                              # -> weights/Any3R
# 依赖（主环境已有）：torch>=2.3 einops safetensors pillow huggingface_hub

# 两种相机输入
uv run sota-real-3d-reconstruction baseline any3r --set all --camera colmap     # 用 methods/colmap/outputs/colmap_cameras.json
uv run sota-real-3d-reconstruction baseline any3r --set all --camera fov --hfov 84
```

- 权重 4.58 GB，**FAIR Noncommercial** 许可；魔搭暂无镜像（2026-12-07 查询为 404），只能走 HuggingFace。
- 输入 512 长边；`prepare_views` 自动把标定缩放到输入分辨率并合成光线场；不做 EXIF 旋转。
- 计时：预处理（读图 + 光线场 + 拼画布）与 forward 分开，各取 3 次最小值；额外记录 CUDA 峰值显存。
- 产物：`methods/any3r/outputs/cloud_any3r_<set>_{calib,fov}.npz`、`any3r_metrics_<set>_{calib,fov}.json`、`final_any3r_<set>_points_{calib,fov}.png`。

## ZipMap

论文：[arXiv 2603.04385](https://arxiv.org/abs/2603.04385)（CVPR 2026）· 代码：<https://github.com/Haian-Jin/ZipMap>

```bash
git clone --depth 1 https://github.com/Haian-Jin/ZipMap.git third_party/zipmap
scripts/download_weights.sh zipmap                      # -> weights/zipmap/checkpoint_aff_inv.pt
uv pip install --python .venv/bin/python einx hydra-core omegaconf easydict   # zipmap 不安装，仅补依赖
uv run sota-real-3d-reconstruction baseline zipmap --set all --device cuda --tag gpu
```

- 518 输入、bf16 autocast、TTT 开启（配置见 `methods/zipmap/adapter.py::CONFIG`）；`depth_conf ≥ 0.5` 过滤；无 RGB。
- 产物：`methods/zipmap/outputs/cloud_zipmap_<set>_gpu.npz`（含内参）、`zipmap_metrics_<set>_gpu.json`。

## ABot-Recon

代码：<https://github.com/amap-cvlab/ABot-Recon> · 权重：<https://modelscope.cn/models/amap_cvlab/ABot-Recon>

```bash
git clone --depth 1 https://github.com/amap-cvlab/ABot-Recon.git third_party/abot-recon
scripts/download_weights.sh abot      # -> weights/abot-recon/{abot_recon.safetensors, configuration.json}
SOTA_REAL_3D_RECONSTRUCTION_ABOT_RECON_DIR=$PWD/third_party/abot-recon \
  uv run sota-real-3d-reconstruction baseline abot --set all --device cuda --tag gpu
```

- ModelScope 仓库**只含权重与配置**，Python 包必须从 GitHub clone（`abot_recon` 目录在仓库根）。
- `ABotRecon.from_pretrained(weights, device, attention_backend="sdpa", loop_closure=False)`，12 帧局部窗口；
  `model.infer` 是端到端封装，计时为端到端口径；`confidence ≥ 0.3` 过滤。
- 不输出内参 → 标定环节标 N/A。

## GLUEMAP

论文：[arXiv 2605.26103](https://arxiv.org/abs/2605.26103)（CVPR 2026）· 代码：<https://github.com/colmap/gluemap>

GLUEMAP 带 C++/pybind11 扩展并钉死依赖版本（`torch==2.4.1`、`pycolmap-cuda12==4.0.4`、`numpy==2.4.3` …），
**必须在它自己的环境里运行**（推荐 micromamba，见其 `INSTALL.md`）。本项目只读它的输出做评估：

```bash
git clone --recurse-submodules https://github.com/colmap/gluemap.git third_party/gluemap
# 在 GLUEMAP 环境内
python demo.py --config configs/example.yaml --images_path data/images \
  --write_path methods/gluemap/outputs/gluemap_images --skip_doppelgangers --coarse_only
# 回到本项目
uv run sota-real-3d-reconstruction baseline gluemap --sparse methods/gluemap/outputs/gluemap_images/coarse_triangulated --set images --wall 37.4
```

- `coarse` 目录只有位姿；有点云的是 `coarse_triangulated`（会因 pycolmap/pyceres ABI 停止，但位姿与点已写出）。
- 内参由 COLMAP 相机参数直接读（`SIMPLE_PINHOLE` 等），已按原图分辨率换算。

## DA3

论文：[arXiv 2511.10647](https://arxiv.org/abs/2511.10647) · 包：`depth-anything-3`

```bash
MAIN=.venv/lib/python3.12/site-packages
uv venv --python .venv/bin/python --system-site-packages .venv-da3
uv pip install --python .venv-da3/bin/python --no-deps depth-anything-3==0.1.1
uv pip install --python .venv-da3/bin/python moviepy==1.0.3 addict e3nn evo fastapi \
  pillow-heif plyfile typer uvicorn transformers tyro ftfy imageio
scripts/download_weights.sh da3
PYTHONPATH=src .venv-da3/bin/python -m sota_real_3d_reconstruction.cli.main baseline da3 --process-res 504
```

## NKSR

论文：[arXiv 2305.19590](https://arxiv.org/abs/2305.19590) · 代码：<https://github.com/nv-tlabs/nksr>

```bash
uv venv --python 3.10 .venv-nksr
uv pip install --python .venv-nksr/bin/python --index-url https://download.pytorch.org/whl/cu118 torch==2.0.0
uv pip install --python .venv-nksr/bin/python numpy scipy pillow pydantic open3d trimesh
uv pip install --python .venv-nksr/bin/python \
  -f "https://nksr.s3.ap-northeast-1.amazonaws.com/whl/torch-2.0.0%2Bcu118.html" nksr
PYTHONPATH=src .venv-nksr/bin/python methods/nksr/scripts/run_nksr.py --set images_lite
```

不走 `sota-real-3d-reconstruction` 入口（主环境 torch 版本不兼容），细节见 [../methods/nksr/README.md](../methods/nksr/README.md)。
