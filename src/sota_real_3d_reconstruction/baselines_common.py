"""方案适配器的公共部分：参考重建、数据集、结果组装、点云导出与截图。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from sota_real_3d_reconstruction.io import load_cache, save_cloud, save_json
from sota_real_3d_reconstruction.metrics.pose import evaluate_result, format_pose_line, reference_index
from sota_real_3d_reconstruction.paths import (
    OUTPUT_DIR, WEIGHTS_DIR, baseline_code_dir, method_outputs_dir, sample_images, weights_subdir,
)
from sota_real_3d_reconstruction.types import CameraView, ReconstructionResult, camera_centers


def add_code_to_path(name: str, subpath: str = "") -> Path:
    """把第三方源码目录加入 sys.path（这些仓库不适合作为依赖安装，版本冲突多）。"""
    root = baseline_code_dir(name)
    if root is None:
        raise FileNotFoundError(
            f"找不到 {name} 源码目录：clone 后设置 SOTA_REAL_3D_RECONSTRUCTION_{name.upper()}_DIR，"
            f"或放到 third_party/{name}（见 docs/baselines.md）")
    target = root / subpath if subpath else root
    if str(target) not in sys.path:
        sys.path.insert(0, str(target))
    return target


def weights_path(name: str, filename: str | None = None) -> Path:
    path = weights_subdir(name)
    if filename:
        path = path / filename
    if not path.exists():
        raise FileNotFoundError(f"找不到权重 {path}（先运行 scripts/download_weights.sh {name.split('-')[0]}）")
    return path


def prepare_sets(set_name: str, frames: int = 0) -> dict[str, list[Path]]:
    """返回 {数据集: 图像列表}；``set_name="all"`` 跑两个数据集，``frames>0`` 只取前 N 帧做冒烟。"""
    names = ("images", "images_lite") if set_name == "all" else (set_name,)
    sets = {n: sample_images(n) for n in names}
    if frames:
        sets = {n: p[:frames] for n, p in sets.items()}
    return sets


def load_reference(cache_file=None):
    """参考重建（14 张 COLMAP）及其 文件名->下标 映射。"""
    ref = load_cache(cache_file)["images"]["colmap"]
    return ref, reference_index(ref)


def result_from_world_points(paths, poses_c2w: np.ndarray, world_points: np.ndarray, confidence: np.ndarray | None,
                             conf_thr: float, method: str, width: int, height: int,
                             focal_factor: float = 0.9) -> tuple[ReconstructionResult, int]:
    """由「camera-to-world 位姿 + 世界点图 + 置信度」组装统一结果（ABot / ZipMap 风格输出）。

    这些方案不输出内参，视锥可视化用 ``focal = focal_factor × 宽`` 的近似值；点云颜色按深度着色（无 RGB）。
    """
    from sota_real_3d_reconstruction.viz.compose import depth_colors

    views = []
    for p, c2w in zip(paths, poses_c2w):
        w2c = np.linalg.inv(np.asarray(c2w, np.float64))
        views.append(CameraView(
            image=str(p), width=width, height=height,
            intrinsics=np.array([[focal_factor * width, 0, width / 2], [0, focal_factor * width, height / 2], [0, 0, 1]]),
            extrinsics=w2c[:3, :4].astype(np.float64)))
    pts = np.asarray(world_points).reshape(-1, 3)
    keep = np.isfinite(pts).all(1)
    if confidence is not None:
        keep &= np.asarray(confidence).reshape(-1) >= conf_thr
    pts = pts[keep].astype(np.float64)
    colors = depth_colors(pts)
    return ReconstructionResult(method=method, views=views, points=pts, colors=colors), int(keep.sum())


def report_and_save(result: ReconstructionResult, set_name: str, seconds: float, out_dir: Path,
                    tag: str = "", render: bool = True, metrics_name: str | None = None,
                    intrinsics: np.ndarray | None = None, extra: dict | None = None) -> dict:
    """统一收尾：位姿指标 + 导出点云 npz（供统一对比图；可带内参）+ 指标 JSON + 可选截图。

    ``intrinsics`` 为 (S,3,3) 原图像素内参时写入 npz，供 ``sota-real-3d-reconstruction calibration`` 汇总。
    """
    ref, ref_index = load_reference()
    suffix = f"_{tag}" if tag else ""
    metrics = evaluate_result(result, ref) if all(v.name in ref_index for v in result.views) else None
    if metrics is not None:
        print(f"[{set_name}] {seconds:.1f}s ({seconds / len(result.views):.2f}s/frame) points={len(result.points):,} "
              + format_pose_line(metrics["pose"]))
    save_cloud(out_dir / f"cloud_{result.method}_{set_name}{suffix}.npz", result.points, camera_centers(result),
               intrinsics=intrinsics, width=result.views[0].width if result.views else None,
               height=result.views[0].height if result.views else None)
    if metrics_name:
        save_json({"time_s": seconds, "s_per_frame": seconds / len(result.views),
                   "points": len(result.points), **(extra or {}), **(metrics or {})},
                  out_dir / f"{metrics_name}_metrics_{set_name}{suffix}.json")
    if render:
        from sota_real_3d_reconstruction.eval.report_assets import render_result
        idx = np.random.default_rng(0).choice(len(result.points), min(350_000, len(result.points)), replace=False)
        sub = ReconstructionResult(method=result.method, views=result.views, points=result.points[idx], colors=result.colors[idx])
        render_result(sub, out_dir / f"final_{result.method}_{set_name}_points{suffix}.png")
    return metrics or {}


class Timer:
    """CUDA 感知的计时器（进入 / 退出调用 synchronize）。"""

    def __init__(self, device: str = "cuda"):
        self.device = device

    def sync(self) -> None:
        if str(self.device).startswith("cuda"):
            import torch
            torch.cuda.synchronize()

    def __enter__(self):
        self.sync()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.sync()
        self.seconds = time.perf_counter() - self.t0


def default_out_dir(method: str | None = None) -> Path:
    """方案默认产物目录：``methods/<method>/outputs``；未指定方法时回退共享 ``outputs/report_assets``。"""
    if method:
        return method_outputs_dir(method)
    return OUTPUT_DIR / "report_assets"


__all__ = [
    "Timer", "add_code_to_path", "default_out_dir", "load_reference", "prepare_sets",
    "report_and_save", "result_from_world_points", "weights_path", "WEIGHTS_DIR",
]
