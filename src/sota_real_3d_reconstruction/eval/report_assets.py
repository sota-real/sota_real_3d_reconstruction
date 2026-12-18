"""报告用 Open3D 离屏截图：各方案点云 + 视锥、对齐叠加、Poisson 表面。

默认按方案写 ``methods/<name>/outputs/final_<set>_<method>_*.png``（对齐叠加写共享 ``outputs/report_assets``）；
报告里固定下来的版本在 docs/figures。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from sota_real_3d_reconstruction.geometry import bbox_diag, umeyama
from sota_real_3d_reconstruction.paths import OUTPUT_DIR, method_outputs_dir
from sota_real_3d_reconstruction.types import ReconstructionResult, camera_centers
from sota_real_3d_reconstruction.viz.open3d_viz import cloud_geometry, frustum_lineset, frustums, render_offscreen


def radial_keep_mask(points: np.ndarray, centers_: np.ndarray, q: float = 98.0) -> np.ndarray:
    """以光心均值为球心，只保留距离在 q 分位以内的点（去离群点）。"""
    mid = centers_.mean(0)
    d = np.linalg.norm(points - mid, axis=1)
    return d <= np.percentile(d, q)


def render_result(result: ReconstructionResult, path, keep_q: float = 95.0, zoom: float = 0.45,
                  point_size: float = 2.5) -> Path:
    """单个方案：点云（去离群）+ 视锥体。"""
    mask = radial_keep_mask(result.points, camera_centers(result), keep_q)
    pts, cols = result.points[mask], result.colors[mask]
    depth = 0.10 * bbox_diag(pts)
    return render_offscreen([cloud_geometry(pts, cols)] + frustums(result, depth), path,
                            point_size=point_size, zoom=zoom)


def render_aligned_overlay(vggt: ReconstructionResult, colmap: ReconstructionResult, path,
                           zoom: float = 0.45) -> Path:
    """Umeyama 对齐后叠加：VGGT-Omega 稀疏蓝灰 + COLMAP 稀疏点按误差着色（绿 <1%，红 ≥1% 轨迹跨度）。"""
    vc, cc = camera_centers(vggt), camera_centers(colmap)
    s, rot, t = umeyama(vc, cc)
    val = (s * (rot @ vggt.points.T)).T + t
    val = val[radial_keep_mask(val, cc, 97.0)]
    cm = radial_keep_mask(colmap.points, cc, 90.0)
    cpts = colmap.points[cm]
    d_c2v, _ = cKDTree(val).query(cpts, k=1, workers=-1)
    span = bbox_diag(cc)
    ec = np.where((d_c2v < 0.01 * span)[:, None], np.array([[0, 165, 80]], np.uint8), np.array([[225, 55, 45]], np.uint8))
    if len(val) > 12_000:
        val = val[np.random.default_rng(0).choice(len(val), 12_000, replace=False)]
    vcol = np.tile(np.array([[140, 175, 230]], np.uint8), (len(val), 1))
    depth = 0.10 * bbox_diag(cpts)
    gray = [frustum_lineset(v, depth, (0.82, 0.82, 0.82)) for v in colmap.views]
    return render_offscreen([cloud_geometry(val, vcol), cloud_geometry(cpts, ec)] + gray, path,
                            point_size=6.0, zoom=zoom)


def _asset_path(out_dir: Path | None, filename: str, *, method: str | None = None, shared: bool = False) -> Path:
    if out_dir is not None:
        return out_dir / filename
    if shared:
        return OUTPUT_DIR / "report_assets" / filename
    return method_outputs_dir(method) / filename


def render_report_assets(cache: dict, out_dir: Path | None = None, sets=("images", "images_lite")) -> list[Path]:
    """生成旧版报告用的全部截图（新报告的统一口径图见 :mod:`sota_real_3d_reconstruction.viz.unified`）。

    ``out_dir=None`` 时按方案分派：VGGT-Omega / COLMAP 截图写各自 ``methods/<name>/outputs``，
    对齐叠加图写共享 ``outputs/report_assets``，VGGT-Omega 的 Poisson 表面写 ``methods/poisson/outputs``；
    给定 ``out_dir`` 时全部写到该目录（兼容旧行为）。
    """
    from sota_real_3d_reconstruction.registry import load_adapter

    poisson_mesh = load_adapter("poisson").poisson_mesh
    if out_dir is not None:
        out_dir = Path(out_dir)
    written = []
    for set_name in sets:
        print(f"[{set_name}]")
        vggt, colmap = cache[set_name]["vggt"], cache[set_name]["colmap"]
        zoom = 0.35 if set_name == "images" else 0.50
        targets = [
            (f"final_{set_name}_vggt_points.png", "vggt_omega", False),
            (f"final_{set_name}_colmap_points.png", "colmap", False),
            (f"final_{set_name}_aligned_overlay.png", None, True),
            (f"final_{set_name}_vggt_surface.png", "poisson", False),
        ]
        paths = []
        for filename, method, shared in targets:
            path = _asset_path(out_dir, filename, method=method, shared=shared)
            path.parent.mkdir(parents=True, exist_ok=True)
            paths.append(path)
        written.append(render_result(vggt, paths[0], keep_q=95.0, zoom=zoom))
        written.append(render_result(colmap, paths[1], keep_q=90.0, zoom=zoom, point_size=9.0))
        written.append(render_aligned_overlay(vggt, colmap, paths[2], zoom))
        mesh = poisson_mesh(vggt, poisson_depth=9)
        written.append(render_offscreen([mesh] + frustums(vggt, 0.10 * bbox_diag(vggt.points)),
                                        paths[3], zoom=zoom))
        print(f"  mesh {len(mesh.vertices):,}v / {len(mesh.triangles):,}f")
    return written
