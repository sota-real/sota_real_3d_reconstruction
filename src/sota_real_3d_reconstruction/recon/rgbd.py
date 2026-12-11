"""VGGT-Omega 稠密深度图的 RGB-D 工具：深度图内参、RGB-D 组装、全像素反投影。"""

from __future__ import annotations

import numpy as np
from PIL import Image

from sota_real_3d_reconstruction.types import CameraView, ReconstructionResult


def depth_intrinsics(view: CameraView) -> np.ndarray:
    """原图像素坐标的内参 -> 深度图分辨率（像素中心对齐）。"""
    h, w = view.depth.shape
    sx, sy = view.width / w, view.height / h
    K = view.intrinsics.astype(np.float64).copy()
    K[0, 0] /= sx
    K[1, 1] /= sy
    K[0, 2] = (K[0, 2] + 0.5) / sx - 0.5
    K[1, 2] = (K[1, 2] + 0.5) / sy - 0.5
    return K


def resized_rgb(view: CameraView) -> np.ndarray:
    """原图缩放到深度图尺寸的 RGB（uint8）。"""
    h, w = view.depth.shape
    return np.asarray(Image.open(view.image).convert("RGB").resize((w, h), Image.LANCZOS))


def confidence_mask(view: CameraView, percentile: float = 20) -> np.ndarray:
    """深度置信度低于分位数的像素视为无效。"""
    return view.depth_confidence >= np.percentile(view.depth_confidence, percentile)


def build_rgbd(result: ReconstructionResult, conf_percentile: float = 20) -> list[tuple]:
    """每个视角：颜色 + 深度组成 Open3D RGBDImage；低置信度深度置 0（无效）。

    返回 ``[(rgbd, K_depth, extrinsics 3x4, w, h), ...]``，供 TSDF 积分使用。
    """
    import open3d as o3d

    out = []
    for v in result.views:
        h, w = v.depth.shape
        color = resized_rgb(v)
        depth = v.depth.astype(np.float32).copy()
        bad = ~confidence_mask(v, conf_percentile)
        depth_trunc = float(np.percentile(depth[~bad], 99.5) * 1.2)
        depth[bad] = 0
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.asarray(color)),
            o3d.geometry.Image(depth),
            depth_scale=1.0,
            depth_trunc=depth_trunc,
            convert_rgb_to_intensity=False,
        )
        out.append((rgbd, depth_intrinsics(v), v.extrinsics, w, h))
    return out


def unproject_all(result: ReconstructionResult, conf_percentile: float = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """全部深度像素反投影（比导出用的降采样点云更密）。

    返回 ``(points (N,3), colors (N,3) uint8, view_id (N,))``，用于近景点云渲染与表面拟合度评估。
    """
    pts, cols, view_id = [], [], []
    for i, v in enumerate(result.views):
        h, w = v.depth.shape
        K = depth_intrinsics(v)
        color = resized_rgb(v)
        keep = confidence_mask(v, conf_percentile)
        uu, vv = np.meshgrid(np.arange(w), np.arange(h))
        z = v.depth.astype(np.float64)
        cam = np.stack([(uu - K[0, 2]) / K[0, 0] * z, (vv - K[1, 2]) / K[1, 1] * z, z], -1)
        R, t = v.extrinsics[:3, :3], v.extrinsics[:3, 3]
        world = (cam - t) @ R
        pts.append(world[keep])
        cols.append(color[keep])
        view_id.append(np.full(int(keep.sum()), i))
    return np.concatenate(pts), np.concatenate(cols), np.concatenate(view_id)
