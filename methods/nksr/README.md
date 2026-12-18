# NKSR

> **一句话**：NVIDIA 的神经核表面重建；本机**未实测**（wheel 源不可达），脚本与独立环境已就绪。

| | |
|---|---|
| 论文 | Neural Kernel Surface Reconstruction（SIGGRAPH 2023，arXiv [2305.19590](https://arxiv.org/abs/2305.19590)）· [PDF](paper/NKSR_2305.19590.pdf) |
| 代码 | <https://github.com/nv-tlabs/nksr> |
| 权重 | 无（训练好的核，随包发布） |
| 脚本 | `methods/nksr/scripts/run_nksr.py` |
| 输入 | 点云 + 法线 |
| 输出 | 网格（本机未实测） |

## 为什么单独一个环境

NKSR 的预编译 wheel 只提供 `torch 2.0.0+cu118`，与本项目主环境（torch 2.15 + cu132）ABI 不兼容，
且 `nksr` **不在 PyPI**，只发布在 `nksr.s3.ap-northeast-1.amazonaws.com`。

| 步骤 | 本机状态 |
|---|---|
| Python 3.10 + torch 2.0.0+cu118 | ✅ `torch.cuda.is_available() == True` |
| `nksr` wheel | ❌ 该 S3 超时 |
| 指标 | 无（不编造） |

## 跑通后做什么

`methods/nksr/scripts/run_nksr.py` 会：

1. 读重建缓存里的 VGGT-Omega 点云，归一化到 [-1,1]；
2. 用 Open3D 估计法线并朝向归一化坐标系原点；
3. `nksr.Reconstructor(device)` → `field.marching_cubes()`；
4. 反归一化 → 导出 `methods/nksr/outputs/surface_nksr_<set>.glb`、斜视截图、点→表面距离与耗时 JSON。

```bash
uv venv --python 3.10 .venv-nksr
uv pip install --python .venv-nksr/bin/python --index-url https://download.pytorch.org/whl/cu118 torch==2.0.0
uv pip install --python .venv-nksr/bin/python numpy scipy pillow pydantic open3d trimesh
uv pip install --python .venv-nksr/bin/python \
  -f "https://nksr.s3.ap-northeast-1.amazonaws.com/whl/torch-2.0.0%2Bcu118.html" nksr
PYTHONPATH=src .venv-nksr/bin/python methods/nksr/scripts/run_nksr.py --set images_lite
```

## 预期价值

NKSR 属于「神经隐式」一类：学习到的核可以补全稀疏区域，理论上比 Poisson 更抗噪、比 TSDF 更平滑。
它能补上本项目表面环节缺失的**学习型**一条腿（另外三条是 Poisson / TSDF / MLS）。
