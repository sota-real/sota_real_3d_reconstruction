"""表面贴合度：输入点云到重建表面的最近距离（% 轨迹跨度）。"""

from __future__ import annotations

import numpy as np


def point_to_surface_distance(mesh, points: np.ndarray) -> np.ndarray:
    """每个点到 open3d TriangleMesh 的最近距离（世界单位）。"""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene.compute_distance(o3d.core.Tensor(np.asarray(points, np.float32))).numpy()


def surface_fit_stats(mesh, points: np.ndarray, span: float, sample: int = 200_000, seed: int = 0) -> dict:
    """点 -> 表面距离的中位数 / p90（% span）。点太多时随机抽样以加速。"""
    points = np.asarray(points)
    if len(points) > sample:
        points = points[np.random.default_rng(seed).choice(len(points), sample, replace=False)]
    d = point_to_surface_distance(mesh, points)
    return {
        "median_pct": float(np.median(d) / span * 100),
        "p90_pct": float(np.percentile(d, 90) / span * 100),
        "verts": int(len(mesh.vertices)),
        "faces": int(len(mesh.triangles)),
    }


def format_fit_line(name: str, stats: dict) -> str:
    return (f"点->表面距离 {name}: 中位 {stats['median_pct']:.2f}% p90 {stats['p90_pct']:.2f}%  "
            f"({stats['verts']:,}v / {stats['faces']:,}f)")
