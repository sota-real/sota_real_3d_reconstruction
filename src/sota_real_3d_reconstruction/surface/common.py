"""网格后处理：清理、顶点色回填、裁掉离点云过远的面（Poisson 封口外壳）。"""

from __future__ import annotations

import numpy as np


def clean_mesh(mesh):
    """去退化面 / 重复点 / 未引用点，并重算法线。"""
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def recolor_mesh(mesh, points: np.ndarray, colors: np.ndarray):
    """从点云最近邻给网格顶点回填颜色（Poisson / RIMLS 不输出顶点色时用）。"""
    import open3d as o3d
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(points, np.float64))
    _, idx = tree.query(np.asarray(mesh.vertices), k=1, workers=-1)
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.asarray(colors)[idx].astype(np.float64) / 255.0)
    return mesh


def keep_large_components(mesh, min_area_frac: float = 0.02):
    """只保留面积占比 >= min_area_frac 的连通分量。

    注意不能只留最大分量：ROI 里机柜 / 墙 / 地板 / 管道互不连通，只留最大分量会把墙和机柜全删掉。
    """
    if not len(mesh.triangles):
        return mesh
    labels, counts, _ = mesh.cluster_connected_triangles()
    labels, counts = np.asarray(labels), np.asarray(counts)
    big = np.where(counts >= min_area_frac * counts.sum())[0]
    mesh.remove_triangles_by_mask(~np.isin(labels, big))
    mesh.remove_unreferenced_vertices()
    return mesh


def trim_far_geometry(mesh, points: np.ndarray, factor: float = 0.015, min_component_area: float = 0.02):
    """删除离输入点云过远的顶点：Poisson 会在开放边界处封口成「外壳」，近景看很碍眼。

    阈值 = factor × 点云包围盒对角线（默认 1.5%），只保留有观测支撑的面。
    """
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(points, np.float64))
    vertices = np.asarray(mesh.vertices)
    d, _ = tree.query(vertices, k=1, workers=-1)
    diag = float(np.linalg.norm(points.max(0) - points.min(0)))
    thr = factor * diag
    mesh.remove_vertices_by_mask(~(d <= thr))
    keep_large_components(mesh, min_component_area)
    clean_mesh(mesh)
    print(f"    距离裁剪 thr {thr:.4f}（{factor:.3f}×{diag:.3f}）："
          f"保留 {len(mesh.vertices):,}v / {len(mesh.triangles):,}f")
    return mesh


def load_glb_mesh(path):
    """读 GLB 为 open3d TriangleMesh（保留顶点色）。"""
    import open3d as o3d
    import trimesh

    tm = trimesh.load(path, force="mesh")
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(tm.vertices, np.float64)),
        o3d.utility.Vector3iVector(np.asarray(tm.faces, np.int32)),
    )
    vc = np.asarray(tm.visual.vertex_colors)
    if vc.size:
        mesh.vertex_colors = o3d.utility.Vector3dVector(vc[:, :3].astype(np.float64) / 255.0)
    mesh.compute_vertex_normals()
    return mesh


def or_default_colors(mesh, gray: float = 0.75) -> np.ndarray:
    """顶点色矩阵；没有顶点色时返回灰色。"""
    vc = np.asarray(mesh.vertex_colors)
    if vc.size == 0:
        vc = np.tile(np.array([[gray, gray, gray]]), (len(mesh.vertices), 1))
    return vc
