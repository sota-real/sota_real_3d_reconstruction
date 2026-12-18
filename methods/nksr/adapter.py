"""NKSR（Neural Kernel Surface Reconstruction, NVIDIA）：神经隐式表面重建。

环境要求（与主环境 ABI 不兼容，需独立 Python 3.10 + torch 2.0.0+cu118）::

    uv venv --python 3.10 .venv-nksr
    uv pip install --python .venv-nksr/bin/python --index-url https://download.pytorch.org/whl/cu118 torch==2.0.0
    uv pip install --python .venv-nksr/bin/python -f "https://nksr.s3.ap-northeast-1.amazonaws.com/whl/torch-2.0.0%2Bcu118.html" nksr

本机状态：wheel 源不可达，**未实测**（见 docs/report.md §4.4(c)）。
"""

from __future__ import annotations

import time

import numpy as np

from sota_real_3d_reconstruction.surface.common import clean_mesh, recolor_mesh

METHOD = "nksr"
DISPLAY_NAME = "NKSR"
CONFIG = {"voxel": 0.0, "detail": 2.0, "normal_radius": 0.03}


def normalize(points: np.ndarray) -> tuple[np.ndarray, float]:
    """NKSR 在 [-1,1] 量级上工作最稳；返回 (center, scale) 以便反算。"""
    center = points.mean(0)
    scale = 1.0 / float(np.abs(points - center).max())
    return center, scale


def nksr_mesh(
    points: np.ndarray,
    colors: np.ndarray | None = None,
    voxel: float = 0.0,
    detail: float = 2.0,
    normal_radius: float = 0.03,
    device: str = "cuda",
) -> tuple:
    """点云（+ Open3D 估计的法线）-> NKSR 场 -> Marching Cubes。返回 ``(mesh, seconds, info)``。"""
    import open3d as o3d
    import torch
    import nksr

    points = np.asarray(points, np.float32)
    if colors is None:
        colors = np.full((len(points), 3), 200, np.uint8)
    center, scale = normalize(points)
    Pn = (points - center) * scale

    # 法线：Open3D 估计 + 朝向归一化坐标系原点（相机簇中心附近）
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Pn.astype(np.float64)))
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=30))
    pcd.orient_normals_towards_camera_location(np.zeros(3))
    N = np.asarray(pcd.normals, np.float32)

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    recon = nksr.Reconstructor(dev)
    if voxel > 0:
        recon.config.voxel_size = voxel
    else:
        recon.config.detail_level = detail
    t0 = time.time()
    field = recon.run(torch.from_numpy(Pn).to(dev), torch.from_numpy(N).to(dev))
    t_sdf = time.time() - t0
    t0 = time.time()
    v, f = field.marching_cubes()
    t_mc = time.time() - t0

    V = v.detach().cpu().numpy().astype(np.float64) / scale + center
    F = f.detach().cpu().numpy().astype(np.int32)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    recolor_mesh(clean_mesh(mesh), points, colors)
    return mesh, t_sdf + t_mc, {"sdf_s": t_sdf, "mc_s": t_mc}


def run(points: np.ndarray, colors: np.ndarray | None = None, **kwargs) -> tuple:
    """注册表统一入口：默认参数等同 :func:`nksr_mesh`（返回 ``(mesh, seconds, info)``）。"""
    return nksr_mesh(points, colors=colors, **kwargs)
