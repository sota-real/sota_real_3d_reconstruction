"""PyMeshLab（MeshLab 2025.7 官方绑定）表面重建。

- :func:`mlab_poisson`：统计离群点去除 + 法向估计 + Screened Poisson（Kazhdan），**本基准采用**。
- :func:`rimls_mesh`：隐式 MLS + Marching Cubes，实测表面破碎（p90 1.08%），**已弃用**，仅留作对照。

安装：``uv sync --extra meshlab``。
"""

from __future__ import annotations

import time

import numpy as np

from sota_real_3d_reconstruction.surface.common import clean_mesh, recolor_mesh, trim_far_geometry

METHOD = "meshlab"
DISPLAY_NAME = "MeshLab Screened Poisson"
CONFIG = {
    "depth": 11,
    "samplespernode": 3.0,
    "pointweight": 4.0,
    "scale": 1.1,
    "outlier_prop": 0.0,
    "knearest": 32,
    "iters": 8,
    "trim_factor": 0.015,
    "min_component_area": 0.02,
}


def _to_open3d(me):
    """pymeshlab Mesh -> open3d TriangleMesh，丢弃非有限顶点并重排面索引。"""
    import open3d as o3d

    V = np.asarray(me.vertex_matrix(), np.float64)
    F = np.asarray(me.face_matrix(), np.int32)
    good = np.isfinite(V).all(1)
    if not good.all():
        remap = -np.ones(len(V), np.int64)
        remap[good] = np.arange(int(good.sum()))
        F = remap[F]
        F = F[(F >= 0).all(1)]
        V = V[good]
        print(f"    丢弃 {int((~good).sum())} 个非有限顶点")
    return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))


def _apply_vertex_color(mesh, me, points, colors):
    """pymeshlab 有顶点色且非常数时直接用，否则从点云回填。"""
    import open3d as o3d

    good = np.isfinite(np.asarray(me.vertex_matrix(), np.float64)).all(1)
    if me.has_vertex_color():
        vc = np.asarray(me.vertex_color_matrix())[good]
        if vc[:, :3].std() > 1e-4:
            mesh.vertex_colors = o3d.utility.Vector3dVector(vc[:, :3])
            return mesh
    return recolor_mesh(mesh, points, colors)


def _add_point_cloud(points: np.ndarray, colors: np.ndarray):
    import pymeshlab

    ms = pymeshlab.MeshSet()
    rgba = np.concatenate([np.asarray(colors, np.float64) / 255.0, np.ones((len(colors), 1))], axis=1)
    ms.add_mesh(pymeshlab.Mesh(np.asarray(points, np.float64), v_color_matrix=rgba))
    return ms


def mlab_poisson(
    points: np.ndarray,
    colors: np.ndarray,
    viewpos,
    depth: int = 11,
    samplespernode: float = 3.0,
    pointweight: float = 4.0,
    scale: float = 1.1,
    outlier_prop: float = 0.0,
    knearest: int = 32,
    iters: int = 8,
    trim_factor: float = 0.015,
    min_component_area: float = 0.02,
    return_seconds: bool = False,
):
    """Screened Poisson：统计离群点去除（可选）+ 法向估计（朝向 viewpos）+ 重建 + 距离裁剪。

    ``outlier_prop`` > 0 时先按 k 近邻距离比例阈值剔除离群点（MeshLab "Select Outliers"）。
    ``trim_factor`` > 0 时按「到点云距离 / bbox 对角线」裁掉 Poisson 封口外壳。
    本基准 ROI 采用参数：depth=10, samplespernode=2, pointweight=6, scale=1.05, trim=0.08。
    """
    ms = _add_point_cloud(points, colors)
    t0 = time.time()
    ms.apply_filter(
        "compute_normal_for_point_clouds", k=16, smoothiter=0, flipflag=False,
        viewpos=np.asarray(viewpos, np.float64),
    )
    if outlier_prop > 0:
        ms.compute_selection_point_cloud_outliers(propthreshold=float(outlier_prop), knearest=int(knearest))
        ms.meshing_remove_selected_vertices()
        print(f"    离群点去除后 {ms.current_mesh().vertex_number():,} 点")
    ms.generate_surface_reconstruction_screened_poisson(
        depth=int(depth), fulldepth=False, samplespernode=float(samplespernode),
        scale=float(scale), pointweight=float(pointweight), iters=int(iters),
    )
    me = ms.current_mesh()
    mesh = _to_open3d(me)
    mesh = _apply_vertex_color(mesh, me, points, colors)
    clean_mesh(mesh)
    if trim_factor > 0:
        mesh = trim_far_geometry(mesh, points, factor=trim_factor, min_component_area=min_component_area)
    mesh.compute_vertex_normals()
    return (mesh, time.time() - t0) if return_seconds else mesh


def rimls_mesh(points: np.ndarray, colors: np.ndarray, viewpos, filterscale: float = 1.5,
               resolution: int = 300, sigman: float = 0.75):
    """RIMLS（隐式 MLS）。**已弃用**：点->表面 p90 1.08%，表面破碎、大量悬空小面，近景不可用。"""
    ms = _add_point_cloud(points, colors)
    ms.apply_filter("compute_normal_for_point_clouds", k=16, smoothiter=0, flipflag=False,
                    viewpos=np.asarray(viewpos, np.float64))
    ms.generate_marching_cubes_rimls(filterscale=filterscale, resolution=resolution, sigman=sigman)
    mesh = _to_open3d(ms.current_mesh())
    recolor_mesh(mesh, points, colors)
    return clean_mesh(mesh)


def run(points: np.ndarray, colors: np.ndarray, viewpos, **kwargs):
    """注册表统一入口：默认参数等同 :func:`mlab_poisson`。"""
    return mlab_poisson(points, colors, viewpos, **kwargs)
