"""重建缓存与指标汇总。

缓存结构：``{"images" | "images_lite": {"vggt": ReconstructionResult, "colmap": ReconstructionResult, ...}}``。
评估时以 **14 张 COLMAP** 为伪参考，其余结果按图像名取公共视图做 Umeyama 对齐。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from sota_real_3d_reconstruction.io import load_cache, save_json, save_pickle
from sota_real_3d_reconstruction.metrics.pose import evaluate_result, format_pose_line, reference_index
from sota_real_3d_reconstruction.paths import CACHE_FILE, OUTPUT_DIR, SET_NAMES, VGGT_CHECKPOINT, sample_images
from sota_real_3d_reconstruction.types import ReconstructionResult


def build_cache(set_names=SET_NAMES, methods=("vggt", "colmap"), device: str = "auto",
                checkpoint=VGGT_CHECKPOINT, cache_file: Path | None = None,
                colmap_workspace: bool = False) -> dict:
    """跑 VGGT-Omega / COLMAP 并写入缓存（耗时端到端，含预处理，仅作参考，不是报告主表口径）。"""
    from sota_real_3d_reconstruction.registry import load_adapter

    cache_file = Path(cache_file) if cache_file else CACHE_FILE
    cache = load_cache(cache_file) if cache_file.is_file() else {}
    for set_name in set_names:
        paths = [str(p) for p in sample_images(set_name)]
        bucket = cache.setdefault(set_name, {})
        for method in methods:
            if method in bucket:
                print(f"[{set_name}/{method}] 已有缓存，跳过")
                continue
            t0 = time.perf_counter()
            if method == "vggt":
                bucket[method] = load_adapter("vggt_omega").reconstruct_with_vggt(
                    paths, checkpoint=checkpoint, device=device)
            elif method == "colmap":
                bucket[method] = load_adapter("colmap").reconstruct_with_colmap(paths)
            else:
                raise ValueError(f"缓存只支持 vggt/colmap，基线方案请用 sota-real-3d-reconstruction baseline：{method}")
            bucket[f"{method}_time"] = time.perf_counter() - t0
            print(f"[{set_name}/{method}] {bucket[f'{method}_time']:.1f}s  {bucket[method].summary()}")
    save_pickle(cache, cache_file)
    print(f"缓存已保存: {cache_file}")
    return cache


def evaluate_cache(cache: dict, out_json: Path | None = None) -> dict:
    """对缓存里每个 数据集/方法 计算位姿 + 点云指标（以 images/colmap 为参考）。"""
    if "colmap" not in cache.get("images", {}):
        raise KeyError("缓存缺少参考重建 images/colmap，先运行 build_cache()")
    ref = cache["images"]["colmap"]
    ref_index = reference_index(ref)
    out = {}
    for set_name, bucket in cache.items():
        for method, result in bucket.items():
            if method.endswith("_time") or not isinstance(result, ReconstructionResult):
                continue
            if result is ref:
                continue
            key = f"{set_name}/{method}"
            metrics = evaluate_result(result, ref)
            metrics["time_s"] = bucket.get(f"{method}_time")
            out[key] = metrics
            print(f"\n[{key}] 点数 {metrics['points']:,}")
            print("  " + format_pose_line(metrics["pose"]))
            c = metrics["cloud"]
            print(f"  点云 中位 {c['ref_to_result_median_pct']:.2f}% | p90 {c['ref_to_result_p90_pct']:.2f}% "
                  f"| 1%内 {c['ref_inlier_1pct']:.1f}%")
    if out_json:
        save_json(out, out_json)
        print(f"\n指标已保存: {out_json}")
    return out


def print_table(metrics: dict) -> None:
    """报告 §2.1 风格的位姿总表。"""
    print("\n| 方案 | 中心 RMSE | 旋转 | 相邻 RPE | 点数 |")
    print("|---|---:|---:|---:|---:|")
    for key, m in metrics.items():
        pm = m["pose"]
        print(f"| {key} | {pm['center_rmse_pct']:.2f}% | {pm['rotation_mean_deg']:.2f}° | "
              f"{pm['rpe_rot_mean_deg']:.2f}° | {m['points']:,} |")


def stability_check(cache: dict, set_name: str = "images_lite", runs: int = 3, device: str = "auto") -> list[dict]:
    """重复运行验证稳定性：COLMAP 少帧时偶发退化；VGGT-Omega 输出确定。"""
    from sota_real_3d_reconstruction.geometry import trajectory_span
    from sota_real_3d_reconstruction.metrics.pose import pose_metrics
    from sota_real_3d_reconstruction.registry import load_adapter
    from sota_real_3d_reconstruction.types import camera_centers

    reconstruct_with_colmap = load_adapter("colmap").reconstruct_with_colmap
    reconstruct_with_vggt = load_adapter("vggt_omega").reconstruct_with_vggt

    ref = cache["images"]["colmap"]
    ref_index = reference_index(ref)
    paths = [str(p) for p in sample_images(set_name)]
    records = []
    print(f"== COLMAP {set_name} 重复 {runs} 次 ==")
    for run in range(runs):
        c = reconstruct_with_colmap(paths)
        pm = pose_metrics(c, ref, ref_index)
        obs = [v.num_observations for v in c.views]
        records.append({"method": "colmap", "run": run + 1, "views": len(c.views), "points": len(c.points),
                        "reproj_px": c.mean_reprojection_error, "min_obs": min(obs), **{k: v for k, v in pm.items() if not k.startswith("_")}})
        print(f"run{run + 1}: views={len(c.views)} pts={len(c.points)} reproj={c.mean_reprojection_error:.3f}px "
              f"obs_min={min(obs)} " + format_pose_line(pm))

    print(f"\n== VGGT-Omega {set_name} 重复 1 次（确认确定性）==")
    v = reconstruct_with_vggt(paths, device=device)
    pm = pose_metrics(v, ref, ref_index)
    cached = cache.get(set_name, {}).get("vggt")
    diff = None
    if cached is not None and len(cached.views) == len(v.views):
        diff = float(np.abs(camera_centers(v) - camera_centers(cached)).max())
        span = trajectory_span(camera_centers(cached))
        print(f"  与缓存相机中心最大差 {diff:.6g}（轨迹跨度 {span:.4f}）")
    print("  " + format_pose_line(pm))
    records.append({"method": "vggt", "run": 1, "views": len(v.views), "points": len(v.points),
                    "center_diff_vs_cache": diff, **{k: v for k, v in pm.items() if not k.startswith("_")}})
    return records


def default_metrics_json() -> Path:
    return OUTPUT_DIR / "metrics.json"
