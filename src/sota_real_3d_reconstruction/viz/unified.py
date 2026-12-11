"""跨方案统一口径对比图。

前面各方案自己的截图坐标系、配色、相机角度都不同，无法直接对比。本模块统一：
    1. 所有点云用**相机中心做 Umeyama 对齐**到参考（14 张 COLMAP）坐标系；
    2. 所有点云用**同一 z 范围**（参考点云的 2%–98% 分位）做 turbo 高度着色；
    3. 所有面板用**同一个虚拟相机**（参考第一帧同向，绕 up 轴转 30°）；
    4. 统一白底、统一点大小。

VGGT-Omega / COLMAP 来自重建缓存；ZipMap / ABot / GLUEMAP / DA3 来自各自导出的 ``cloud_<method>_<set>.npz``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sota_real_3d_reconstruction.geometry import apply_similarity, umeyama
from sota_real_3d_reconstruction.io import load_cache, load_cloud
from sota_real_3d_reconstruction.metrics.pose import reference_index
from sota_real_3d_reconstruction.types import ReconstructionResult, camera_centers
from sota_real_3d_reconstruction.viz.camera import view_from_frame
from sota_real_3d_reconstruction.viz.compose import color_by_height, compose, to_pil
from sota_real_3d_reconstruction.viz.raster import render_points

# (显示名, npz 文件名模板)；缓存里的两个方案单独处理
CLOUD_METHODS = (
    ("Any3R", "cloud_any3r_{set}_calib.npz"),
    ("Any3R (no calib)", "cloud_any3r_{set}_fov.npz"),
    ("ZipMap", "cloud_zipmap_{set}_gpu.npz"),
    ("ABot-Recon", "cloud_abot_{set}_gpu.npz"),
    ("GLUEMAP", "cloud_gluemap_{set}.npz"),
    ("DA3", "cloud_da3_{set}.npz"),
)


def load_method_clouds(set_name: str, cache: dict, cloud_dirs: list[Path]) -> dict[str, tuple]:
    """返回 {名称: (points, centers, s, R, t)}，全部对齐到 ``cache["images"]["colmap"]`` 参考系。"""
    ref = cache["images"]["colmap"]
    ref_by_name = reference_index(ref)
    ref_c_full = camera_centers(ref)
    vggt, colmap = cache[set_name]["vggt"], cache[set_name]["colmap"]
    out = {"VGGT-Omega": (vggt.points, camera_centers(vggt), vggt.views),
           "COLMAP (sparse)": (colmap.points, camera_centers(colmap), colmap.views)}
    for label, template in CLOUD_METHODS:
        for directory in cloud_dirs:
            path = Path(directory) / template.format(set=set_name)
            if path.exists():
                points, centers = load_cloud(path)
                out[label] = (points, centers, vggt.views)
                break

    aligned = {}
    for name, (pts, cen, views) in out.items():
        if name.startswith("COLMAP"):
            aligned[name] = (pts, cen, 1.0, np.eye(3), np.zeros(3))
            continue
        idx = [ref_by_name[v.name] for v in views if v.name in ref_by_name]
        if len(idx) != len(cen):
            print(f"  {name}: 帧数与参考不匹配，跳过对齐（{len(cen)} vs {len(idx)}）")
            aligned[name] = (pts, cen, 1.0, np.eye(3), np.zeros(3))
            continue
        s, R, t = umeyama(cen, ref_c_full[idx])
        aligned[name] = (pts, cen, s, R, t)
    return aligned


def _trajectory_points(Cc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """相机中心 + 相邻连线采样点（红色），用于位姿轨迹图。"""
    segs = np.concatenate([a + np.linspace(0, 1, 40)[:, None] * (b - a) for a, b in zip(Cc[:-1], Cc[1:])]) \
        if len(Cc) > 1 else Cc
    pts = np.concatenate([segs, Cc])
    cols = np.concatenate([
        np.tile(np.array([220, 40, 40], np.uint8), (len(segs), 1)),
        np.tile(np.array([160, 0, 0], np.uint8), (len(Cc), 1))])
    return pts, cols


def unified_compare(set_name: str, cache: dict, out_dir: Path, cloud_dirs: list[Path],
                    W: int = 1100, H: int = 900) -> list[Path]:
    """生成某数据集的点云对比图与位姿轨迹对比图，返回输出路径。"""
    ref = cache["images"]["colmap"]
    transformed = {
        name: (apply_similarity(pts, s, R, t), apply_similarity(cen, s, R, t))
        for name, (pts, cen, s, R, t) in load_method_clouds(set_name, cache, cloud_dirs).items()
    }

    R0 = ref.views[0].extrinsics[:3, :3]
    up = -R0[1]
    all_pts = np.concatenate([v[0] for v in transformed.values()])
    lo, hi = np.percentile(all_pts, [1, 99], axis=0)
    target, extent = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
    R, t, K, _, _ = view_from_frame(R0, target, extent, up_offset=0.2, yaw_deg=30.0, W=W, H=H)

    # 统一 z 范围（以参考点云为准），保证同一高度同色
    zlo, zhi = np.percentile(ref.points[:, 2], [2, 98])

    panels, panels_pose = [], []
    for name, (Pp, Cc) in transformed.items():
        img = render_points(Pp, color_by_height(Pp, zlo, zhi), R, t, K, W, H, radius=3, ss=1, bg=1.0)
        panels.append((to_pil(img), f"{name}  ({len(Pp):,} pts)"))

        ref_c_all = camera_centers(ref)
        rlo, rhi = ref_c_all.min(0), ref_c_all.max(0)
        rt, rext = (rlo + rhi) / 2, float(np.linalg.norm(rhi - rlo))
        R2, t2, K2, _, _ = view_from_frame(R0, rt, rext, up_offset=0.45, yaw_deg=30.0,
                                           dist_factor=1.35, fov=42.0, W=W, H=H)
        pts, cols = _trajectory_points(Cc)
        panels_pose.append((to_pil(render_points(pts, cols, R2, t2, K2, W, H, radius=5, ss=1, bg=1.0)),
                            f"{name}  ({len(Cc)} cams)"))

    out_dir = Path(out_dir)
    return [compose(panels, out_dir / f"unified_clouds_{set_name}.png"),
            compose(panels_pose, out_dir / f"unified_poses_{set_name}.png")]


def reference_from_cache(cache_file=None) -> ReconstructionResult:
    """只读参考重建（14 张 COLMAP）。"""
    return load_cache(cache_file)["images"]["colmap"]
