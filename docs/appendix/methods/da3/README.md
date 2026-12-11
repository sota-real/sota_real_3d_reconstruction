# Depth Anything 3（DA3）

> **一句话**：前馈「任意视图 → 深度 + 位姿」的大模型；**本机未实测**（1.64 GB 权重未下载完成），适配器已就绪。

| | |
|---|---|
| 论文 | Depth Anything 3: Recovering the Visual Space from Any Views（arXiv [2511.10647](https://arxiv.org/abs/2511.10647)）· [PDF](paper/DepthAnything3_2511.10647.pdf) |
| 包 | `depth-anything-3==0.1.1`（PyPI，依赖较重，需独立 venv） |
| 权重 | HuggingFace `depth-anything/DA3-LARGE` 1.64 GB（魔搭无镜像） |
| 适配器 | `src/sota_real_3d_reconstruction/baselines/da3.py` |
| 输入 | 多视图 RGB；不需要内参 / 位姿 |
| 输出 | 深度 + 置信度 · 位姿 · 内参 · 点云 |

## 方法

单目 / 多视图统一的深度基础模型：输入图像序列，输出每视图的深度、置信度、**camera-to-world 位姿（4×4）**与内参（3×3）。
本次计划测 `DA3-LARGE`、`process_res=504`。

## 状态

| 项目 | 状态 |
|---|---|
| 独立环境（复用主环境 torch 2.15 + `depth-anything-3==0.1.1`） | ✅ 可 `import depth_anything_3.api` |
| 适配器 `baselines/da3.py` | ✅ 已写并修正（原脚本缺宽高、颜色与指标键名） |
| 权重 | ❌ 未完成：hf-mirror 单连接约 1 MB/min，9 分钟只下到 4.4 MB / 1.64 GB |
| 指标 | 无（不编造） |

权重到位后一条命令补测：

```bash
scripts/download_weights.sh da3                     # 或手动放到 weights/da3-large
PYTHONPATH=src .venv-da3/bin/python -m sota_real_3d_reconstruction.cli.main baseline da3 --process-res 504
```

## 预计的价值

- **与 VGGT-Omega 同代、但训练数据与监督不同**：可作为「前馈位姿」的第二条独立证据，验证 VGGT-Omega 的 0.29% 不是数据巧合。
- 输出内参与位姿，可并入 [calibration.md](../../../calibration.md) 的标定对比。
- 需要独立环境（依赖 `transformers` 等与主环境冲突），环境搭建见 [baselines.md](../../../baselines.md#da3)。

## 复现（权重到位后）

```bash
# 1) 独立环境
uv venv --python .venv/bin/python --system-site-packages .venv-da3
uv pip install --python .venv-da3/bin/python --no-deps depth-anything-3==0.1.1
uv pip install --python .venv-da3/bin/python moviepy==1.0.3 addict e3nn evo fastapi pillow-heif \
  plyfile typer uvicorn transformers tyro ftfy imageio

# 2) 权重 + 推理
scripts/download_weights.sh da3
PYTHONPATH=src .venv-da3/bin/python -m sota_real_3d_reconstruction.cli.main baseline da3
```

产物：`outputs/report_assets/cloud_da3_<set>.npz`、`da3_metrics_<set>.json`，并会被 `sota-real-3d-reconstruction compare` 自动纳入统一对比图（`CLOUD_METHODS` 已含 DA3）。
