"""Depth Anything 3（DA3-LARGE）：前馈多视图深度 + 相机位姿。

论文：arXiv 2511.10647（paper/DepthAnything3_2511.10647.pdf）
包：``depth-anything-3``（依赖较重，建议独立环境，见 docs/baselines.md）
权重：HuggingFace ``depth-anything/DA3-LARGE``（1.64 GB，ModelScope 无镜像）

状态：**未实测**。环境与脚本就绪，权重下载受限（hf-mirror 约 1 MB/min）。

API 约定：``model.inference(paths, process_res=504)`` 返回
``Prediction(depth N,H,W; conf; extrinsics N,4,4 camera-to-world; intrinsics N,3,3)``。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from sota_real_3d_reconstruction.baselines_common import Timer, default_out_dir, prepare_sets, report_and_save
from sota_real_3d_reconstruction.types import CameraView, ReconstructionResult

METHOD = "da3"
DISPLAY_NAME = "Depth Anything 3"
CONFIG = {"process_res": 504, "conf_percentile": 20}


def build_result(pred, paths, conf_percentile: float = 20) -> ReconstructionResult:
    """DA3 Prediction -> 统一结果。DA3 的 extrinsics 为 camera-to-world（4×4），这里转成 world-to-camera。"""
    depth = np.asarray(pred.depth, np.float32)          # N,H,W
    ext = np.asarray(pred.extrinsics, np.float64)       # N,4,4 c2w
    K = np.asarray(pred.intrinsics, np.float64)         # N,3,3
    conf = None if getattr(pred, "conf", None) is None else np.asarray(pred.conf, np.float32)

    views, pts = [], []
    for i, p in enumerate(paths):
        c2w = ext[i]
        w2c = np.linalg.inv(c2w)
        d = depth[i]
        h, w = d.shape
        uu, vv = np.meshgrid(np.arange(w), np.arange(h))
        ray = np.stack([(uu - K[i][0, 2]) / K[i][0, 0], (vv - K[i][1, 2]) / K[i][1, 1], np.ones_like(uu)], -1)
        Xc = ray * d[..., None]                               # (H,W,3) 相机系点
        Pw = (Xc @ c2w[:3, :3].T + c2w[:3, 3]).reshape(-1, 3)
        ok = np.isfinite(Pw).all(1) & (d.reshape(-1) > 0)
        if conf is not None:
            ok &= conf[i].reshape(-1) >= np.percentile(conf[i], conf_percentile)
        pts.append(Pw[ok])
        views.append(CameraView(
            image=str(p), width=int(K[i][0, 2] * 2), height=int(K[i][1, 2] * 2), intrinsics=K[i],
            extrinsics=w2c[:3, :4], depth=d, depth_confidence=None if conf is None else conf[i]))
    points = np.concatenate(pts) if pts else np.zeros((0, 3))
    colors = np.full((len(points), 3), 200, np.uint8)          # DA3 不输出颜色，统一对比图按高度着色
    return ReconstructionResult(method="da3", views=views, points=points.astype(np.float64), colors=colors)


def run_da3(weights: Path | None = None, process_res: int = 504, device: str = "cuda",
            out_dir: Path | None = None) -> dict:
    from depth_anything_3.api import DepthAnything3

    if weights is None:
        from sota_real_3d_reconstruction.paths import weights_subdir
        weights = weights_subdir("da3-large")
    t0 = time.perf_counter()
    model = DepthAnything3.from_pretrained(str(weights)).to(device).eval()
    print(f"模型加载 {time.perf_counter() - t0:.1f}s（不计入）")

    import torch
    with torch.inference_mode():                                                    # 预热
        model.inference([str(p) for p in prepare_sets("images_lite")["images_lite"][:2]], process_res=process_res)
    torch.cuda.synchronize()

    out_dir = Path(out_dir) if out_dir else default_out_dir("da3")
    summary = {}
    for name, paths in prepare_sets("all").items():
        paths = [str(p) for p in paths]
        with Timer(device) as t:
            pred = model.inference(paths, process_res=process_res)
        result = build_result(pred, paths)
        metrics = report_and_save(result, name, t.seconds, out_dir, metrics_name="da3",
                                  intrinsics=np.stack([v.intrinsics for v in result.views]))
        summary[name] = {"seconds": t.seconds, "points": len(result.points), **metrics}
    return summary


def add_parser(sub) -> None:
    p = sub.add_parser("da3", help="Depth Anything 3 位姿 + 深度（需 depth-anything-3 与权重）")
    p.add_argument("--weights", default=None)
    p.add_argument("--process-res", type=int, default=504)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None, help="输出目录（默认 methods/da3/outputs）")
    p.set_defaults(func=lambda a: run_da3(a.weights, a.process_res, a.device, a.out))


def run(**kwargs) -> dict:
    """注册表统一入口：等同 :func:`run_da3`。"""
    return run_da3(**kwargs)
