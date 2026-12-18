"""GLUEMAP：Global Structure-from-Motion Meets Feedforward Reconstruction（CVPR 2026）。

论文：arXiv 2605.26103（paper/GLUEMAP_2605.26103.pdf）
代码：https://github.com/colmap/gluemap（需独立环境：Ceres / pybind11 扩展 + 多个前馈 backbone）

GLUEMAP 输出 COLMAP 稀疏模型（位姿 + SIFT 三角化点），因此这里**不重跑 GLUEMAP**，
只读取其输出目录并转换为统一结果做评估。运行方式见 docs/baselines.md。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from sota_real_3d_reconstruction.baselines_common import default_out_dir, prepare_sets, report_and_save
from sota_real_3d_reconstruction.registry import load_adapter
from sota_real_3d_reconstruction.types import CameraView, ReconstructionResult
from sota_real_3d_reconstruction.viz.compose import depth_colors

METHOD = "gluemap"
DISPLAY_NAME = "GLUEMAP"
CONFIG = {"sparse_reader": "pycolmap"}


def _intrinsics_from_camera(cam) -> tuple[np.ndarray, np.ndarray]:
    """COLMAP 相机 -> (3x3 内参, 畸变系数)。与 ``methods/colmap/adapter.py::reconstruct_with_colmap`` 同一换算。"""
    colmap_distortion = load_adapter("colmap").colmap_distortion

    p = np.asarray(cam.params, dtype=np.float64)
    if cam.model.name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL",
                          "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        fx = fy = p[0]
        cx, cy = p[1], p[2]
    else:
        fx, fy, cx, cy = p[:4]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    return K, colmap_distortion(cam.model.name, cam.params)


def load_sparse(sparse_dir: str | Path, image_dir: Path | None = None, contiguous_only: bool = False) -> ReconstructionResult:
    """读取 COLMAP 稀疏模型（``pycolmap.Reconstruction``，可以是 GLUEMAP 输出或 colmap sparse/0）。

    ``image_dir`` 给定时把图像名映射回样例路径（data/images 下同名文件），否则用模型里的名字。
    ``contiguous_only`` 为真时按文件名排序后只保留与样例集连续匹配的那些视图（GLUEMAP 可能只用部分图像）。
    """
    import pycolmap

    rec = pycolmap.Reconstruction(str(sparse_dir))
    entries = []
    for img in rec.images.values():
        M = np.asarray(img.cam_from_world().matrix(), dtype=np.float64)
        K, dist = _intrinsics_from_camera(img.camera)
        image = img.name
        if image_dir is not None and (Path(image_dir) / img.name).exists():
            image = str(Path(image_dir) / img.name)
        entries.append((img.name, CameraView(
            image=image, width=int(img.camera.width), height=int(img.camera.height),
            intrinsics=K, extrinsics=M[:3, :4], camera_model=img.camera.model.name,
            distortion=dist, num_observations=len(img.points2D))))
    entries.sort(key=lambda e: e[0])
    if contiguous_only and image_dir is not None:
        wanted = [p.name for p in sorted(Path(image_dir).glob("*.JPG"))]
        present = {n for n, _ in entries}
        first = min((wanted.index(n) for n in present if n in wanted), default=0)
        run = []
        for name in wanted[first:]:
            if name not in present:
                break
            run.append(name)
        entries = [e for e in entries if e[0] in run]
    views = [v for _, v in entries]

    ids = [img_id for img_id, img in rec.images.items() if img.name in {n for n, _ in entries}]
    pts = np.array([p.xyz for pid, p in rec.points3D.items() if p.track.length()], dtype=np.float64)
    cols = np.array([p.color for pid, p in rec.points3D.items() if p.track.length()], dtype=np.uint8)
    if len(pts) and not np.any(cols):
        cols = depth_colors(pts)
    return ReconstructionResult(method="gluemap", views=views, points=pts, colors=cols,
                                point_track_length=np.array([p.track.length() for p in rec.points3D.values()]),
                                mean_reprojection_error=float(rec.compute_mean_reprojection_error()))


def evaluate_gluemap(sparse_dir: str | Path, set_name: str, wall_seconds: float | None = None,
                     out_dir: Path | None = None) -> dict:
    """评估 GLUEMAP 稀疏输出：位姿指标 + 点云导出 + 截图。``wall_seconds`` 为手工记录的端到端耗时。"""
    from sota_real_3d_reconstruction.paths import DATA_DIR

    result = load_sparse(sparse_dir, image_dir=DATA_DIR / set_name)
    out_dir = Path(out_dir) if out_dir else default_out_dir("gluemap")
    seconds = wall_seconds if wall_seconds is not None else float("nan")
    metrics = report_and_save(result, set_name, seconds, out_dir, metrics_name="gluemap",
                              intrinsics=np.stack([v.intrinsics for v in result.views]))
    metrics["wall_s"] = wall_seconds
    return metrics


def add_parser(sub) -> None:
    p = sub.add_parser("gluemap", help="评估 GLUEMAP 输出的 COLMAP 稀疏模型（不重跑）")
    p.add_argument("--sparse", required=True, help="GLUEMAP 输出的 sparse/0 目录")
    p.add_argument("--set", required=True, choices=["images", "images_lite"])
    p.add_argument("--wall", type=float, default=None, help="端到端耗时（秒），写入指标 JSON")
    p.add_argument("--out", default=None, help="输出目录（默认 methods/gluemap/outputs）")
    p.set_defaults(func=lambda a: evaluate_gluemap(a.sparse, a.set, a.wall, a.out))


def run(sparse_dir: str | Path, set_name: str, wall_seconds: float | None = None,
        out_dir: Path | None = None) -> dict:
    """注册表统一入口：等同 :func:`evaluate_gluemap`。"""
    return evaluate_gluemap(sparse_dir, set_name, wall_seconds=wall_seconds, out_dir=out_dir)
