"""Open3D TSDF 深度融合：逐视角深度图积分 + Marching Cubes。

与 Poisson 不同，TSDF 只在有深度观测的地方生成表面，管道与墙面之间的空隙得以保留。

- :func:`tsdf_mesh`：legacy ``UniformTSDFVolume``，固定立方体，小场景最快（ROI 0.3 s）。
- :func:`voxel_block_grid_mesh`：Open3D 0.20 Tensor API 稀疏 TSDF，内存随观测区域增长，
  几何与 legacy 等价，大场景更省内存；小场景反而更慢（块分配开销）。

注：Open3D 0.20 的 ``ScalableTSDFVolume`` 对本数据的积分结果为空，故 legacy 版用 Uniform + 显式包围盒。
"""

from __future__ import annotations

import time

import numpy as np

from sota_real_3d_reconstruction.recon.rgbd import build_rgbd, confidence_mask, depth_intrinsics, resized_rgb
from sota_real_3d_reconstruction.surface.common import clean_mesh, recolor_mesh
from sota_real_3d_reconstruction.types import ReconstructionResult

METHOD = "tsdf"
DISPLAY_NAME = "Open3D TSDF"
CONFIG = {"voxel": 0.004, "block_resolution": 16, "block_count": 100_000, "conf_percentile": 20}


def tsdf_mesh(rgbd_views: list[tuple], origin, length: float, voxel: float):
    """均匀 TSDF 体积（立方体 [origin, origin+length]）。体素 0.01 时全场景约 9 千万体素、2 GB 内存。

    rgbd_views 来自 :func:`sota_real_3d_reconstruction.recon.rgbd.build_rgbd`。
    """
    import open3d as o3d

    resolution = int(np.ceil(length / voxel)) + 1
    vol = o3d.pipelines.integration.UniformTSDFVolume(
        length=float(length),
        resolution=resolution,
        sdf_trunc=4.0 * voxel,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        origin=np.asarray(origin, np.float64),
    )
    for rgbd, K, E, w, h in rgbd_views:
        intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        E4 = np.eye(4)
        E4[:3, :4] = E
        vol.integrate(rgbd, intrinsic, E4)
    return clean_mesh(vol.extract_triangle_mesh())


def voxel_block_grid_mesh(
    result: ReconstructionResult,
    voxel: float = 0.004,
    block_resolution: int = 16,
    block_count: int = 100_000,
    conf_percentile: float = 20,
):
    """Open3D 0.20 ``VoxelBlockGrid``（Tensor 版稀疏 TSDF）。

    需要 ``o3d.t.geometry.Image`` 输入与 4×4 外参；先 ``compute_unique_block_coordinates`` 再 ``integrate``。
    返回 ``(mesh, seconds)``。
    """
    import open3d as o3d
    import open3d.core as o3c

    t0 = time.time()
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
        attr_channels=((1,), (1,), (3,)),
        voxel_size=voxel,
        block_resolution=block_resolution,
        block_count=block_count,
    )
    for view in result.views:
        h, w = view.depth.shape
        depth = view.depth.astype(np.float32).copy()
        depth[~confidence_mask(view, conf_percentile)] = 0
        color = resized_rgb(view).astype(np.float32) / 255.0
        K = depth_intrinsics(view)
        dmax = float(np.percentile(depth[depth > 0], 99.5) * 1.2)
        intr, extr = o3c.Tensor(K), o3c.Tensor(np.vstack([view.extrinsics, [0, 0, 0, 1]]).astype(np.float64))
        depth_img = o3d.t.geometry.Image(o3c.Tensor(depth[..., None].astype(np.float32)))
        color_img = o3d.t.geometry.Image(o3c.Tensor(color.astype(np.float32)))
        frustum = vbg.compute_unique_block_coordinates(depth_img, intr, extr, depth_scale=1.0, depth_max=dmax)
        vbg.integrate(frustum, depth_img, color_img, intr, extr, depth_scale=1.0, depth_max=dmax)
    tm = vbg.extract_triangle_mesh()
    V = tm.vertex.positions.numpy().astype(np.float64)
    F = tm.triangle.indices.numpy().astype(np.int32)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    if len(tm.vertex.colors.numpy()):
        mesh.vertex_colors = o3d.utility.Vector3dVector(tm.vertex.colors.numpy().astype(np.float64))
    else:
        recolor_mesh(mesh, result.points, result.colors)
    return clean_mesh(mesh), time.time() - t0


def tsdf_bounds(points: np.ndarray, scale: float = 1.0, padding: float = 0.0) -> tuple[np.ndarray, float]:
    """给一组点算 TSDF 立方体，返回 ``(origin, side)``。

    side = scale × 最大边长 + padding。ROI 用 ``scale=1.6`` 把地板 / 机柜也包进来；
    全场景用 ``padding=0.2`` 稍微外扩避免边界被截。
    """
    lo, hi = points.min(0), points.max(0)
    side = scale * float((hi - lo).max()) + padding
    return (lo + hi) / 2 - side / 2, side


def run(result: ReconstructionResult, **kwargs):
    """注册表统一入口：调用 :func:`voxel_block_grid_mesh`（返回 ``(mesh, seconds)``）。"""
    return voxel_block_grid_mesh(result, **kwargs)
