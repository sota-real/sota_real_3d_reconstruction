"""Open3D Poisson 表面重建。

Kazhdan & Hoppe, Screened Poisson（本实现为 Open3D 自带版本）。
Poisson 会把点云「糊」成封闭水密面：相邻结构（管道与墙面之间的缝隙）容易被填平，
因此只适合快速预览；细长结构请用 PyMeshLab 版或 TSDF。
"""

from __future__ import annotations

import numpy as np

from sota_real_3d_reconstruction.geometry import bbox_diag
from sota_real_3d_reconstruction.surface.common import clean_mesh, recolor_mesh
from sota_real_3d_reconstruction.types import ReconstructionResult, camera_centers

METHOD = "poisson"
DISPLAY_NAME = "Open3D Poisson"
CONFIG = {
    "poisson_depth": 9,
    "density_quantile": 0.02,
    "normal_radius_factor": 0.05,
    "keep_largest_component": True,
}


def poisson_mesh(
    result: ReconstructionResult,
    poisson_depth: int = 9,
    density_quantile: float = 0.02,
    normal_radius_factor: float = 0.05,
    keep_largest_component: bool = True,
):
    """由点云做 Poisson 表面重建，返回带顶点色的 open3d TriangleMesh。

    - 法线朝向相机：Poisson 需要一致的向外法线，用离该点最近的相机中心做朝向参考
    - 低密度区域裁剪：Poisson 在点云边缘 / 离群处会虚构面片，按密度分位数裁掉
    - 顶点颜色：Poisson 不保留颜色，用原始点云的最近邻颜色回填

    COLMAP 稀疏点云（几千点）也能跑，但表面质量有限。
    """
    import open3d as o3d

    if len(result.points) < 10:
        raise ValueError("点太少，无法做表面重建")

    scene_size = bbox_diag(result.points)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(result.points.astype(np.float64))
    cloud.colors = o3d.utility.Vector3dVector(result.colors.astype(np.float64) / 255.0)
    cloud.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius_factor * scene_size, max_nn=60)
    )
    # 法线朝向观测该点最近的相机（open3d 单相机 API 只支持一个位置，这里手动向量化）
    centers = camera_centers(result)
    normals = np.asarray(cloud.normals).copy()
    points_np = np.asarray(cloud.points)
    nearest_cam = ((points_np[:, None, :] - centers[None, :, :]) ** 2).sum(-1).argmin(1)
    view_dir = centers[nearest_cam] - points_np
    flip = (normals * view_dir).sum(1) < 0
    normals[flip] *= -1.0
    cloud.normals = o3d.utility.Vector3dVector(normals)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=poisson_depth)
    densities = np.asarray(densities)
    if density_quantile > 0:
        mesh.remove_vertices_by_mask(densities <= np.quantile(densities, density_quantile))
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_unreferenced_vertices()

    if keep_largest_component:
        labels = np.asarray(mesh.cluster_connected_triangles()[0])
        if len(labels) > 1:
            largest = np.bincount(labels).argmax()
            mesh.remove_triangles_by_mask(labels != largest)
            mesh.remove_unreferenced_vertices()

    recolor_mesh(mesh, result.points, result.colors)
    mesh.compute_vertex_normals()
    return mesh


def optimized_poisson_mesh(result: ReconstructionResult, max_triangles: int = 180_000, smooth_iters: int = 8):
    """Poisson depth=10 + 密度 1% 裁剪 + Taubin 平滑 + 二次误差简化。

    这是早期「快速优化」路线；细节不如 PyMeshLab 版，保留作对照（docs/figures/final_surface_optimized.png）。
    """
    mesh = poisson_mesh(result, poisson_depth=10, density_quantile=0.01, normal_radius_factor=0.04)
    mesh = mesh.filter_smooth_taubin(number_of_iterations=smooth_iters)
    recolor_mesh(mesh, result.points, result.colors)
    if len(mesh.triangles) > max_triangles:
        mesh = mesh.simplify_quadric_decimation(max_triangles)
        recolor_mesh(mesh, result.points, result.colors)
    return clean_mesh(mesh)


def run(result: ReconstructionResult, **kwargs):
    """注册表统一入口：默认参数等同 :func:`poisson_mesh`。"""
    return poisson_mesh(result, **kwargs)
