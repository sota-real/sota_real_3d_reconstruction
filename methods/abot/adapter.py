"""ABot-Recon（高德）：前馈位姿 + 世界点，12 帧局部窗口（可选 loop closure）。

代码 / 权重：ModelScope ``amap_cvlab/ABot-Recon``（含 ``abot_recon`` 包与 ``abot_recon.safetensors`` 3.8 GB）
技术报告：https://github.com/amap-cvlab/ABot-Recon（paper/ABot-Recon_TechReport.pdf）

本机实测：14 张连续段关闭 loop closure 时发生整段漂移（中心 RMSE 29.10%），7 张恢复到 5.91%；
结论：不要用于长连续段，见 docs/report.md §2.2。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from sota_real_3d_reconstruction.baselines_common import (
    Timer, add_code_to_path, default_out_dir, prepare_sets, report_and_save, result_from_world_points, weights_path,
)

METHOD = "abot"
DISPLAY_NAME = "ABot-Recon"
ORIGINAL_SIZE = (6220, 4141)                 # 样例原图宽高
CONF_THRESHOLD = 0.3
CONFIG = {"original_size": ORIGINAL_SIZE, "conf_threshold": CONF_THRESHOLD, "loop_closure": False}


def load_model(device: str = "cuda"):
    add_code_to_path("abot-recon")
    from abot_recon import ABotRecon

    return ABotRecon.from_pretrained(str(weights_path("abot-recon")), device=device,
                                     attention_backend="sdpa", loop_closure=False)


def run_abot(set_name: str = "all", device: str = "cuda", frames: int = 0, tag: str = "",
             out_dir: Path | None = None, loop_closure: bool = False) -> dict:
    """``model.infer`` 为端到端封装（含窗口调度与预处理），计时为端到端口径。"""
    model = load_model(device)
    warm = [str(p) for p in prepare_sets("images_lite")["images_lite"][:2]]
    model.infer(warm, output_world_points=False, output_confidence=False, loop_closure=False)
    print("warmup done")

    out_dir = Path(out_dir) if out_dir else default_out_dir("abot")
    summary = {}
    for name, paths in prepare_sets(set_name, frames).items():
        paths = [str(p) for p in paths]
        with Timer(device if str(device).startswith("cuda") else None) as t:
            res = model.infer(paths, output_world_points=True, output_confidence=True,
                              confidence_threshold=0.0, loop_closure=loop_closure)
        w, h = ORIGINAL_SIZE
        result, npts = result_from_world_points(
            paths, res.camera_poses.cpu().numpy(), res.world_points.cpu().numpy(),
            res.confidence.cpu().numpy(), CONF_THRESHOLD, "abot", w, h)
        metrics = report_and_save(result, name, t.seconds, out_dir, tag=tag, render=not frames, metrics_name="abot")
        print(f"[{name}] {t.seconds:.1f}s ({t.seconds / len(paths):.2f}s/frame) points={npts:,}")
        summary[name] = {"time_s": t.seconds, "s_per_frame": t.seconds / len(paths), "points": npts, **metrics}
    return summary


def add_parser(sub) -> None:
    p = sub.add_parser("abot", help="ABot-Recon 位姿 + 点云（需 third_party/abot-recon 与 ModelScope 权重）")
    p.add_argument("--set", default="all", choices=["all", "images", "images_lite"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--frames", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--loop-closure", action="store_true")
    p.add_argument("--out", default=None, help="输出目录（默认 methods/abot/outputs）")
    p.set_defaults(func=lambda a: run_abot(a.set, a.device, a.frames, a.tag, a.out, a.loop_closure))


def run(**kwargs) -> dict:
    """注册表统一入口：等同 :func:`run_abot`。"""
    return run_abot(**kwargs)
