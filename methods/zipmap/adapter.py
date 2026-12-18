"""ZipMap：Linear-Time Stateful 3D Reconstruction via Test-Time Training（CVPR 2026）。

论文：arXiv 2603.04385（paper/ZipMap_2603.04385.pdf）
代码：https://github.com/Haian-Jin/ZipMap（clone 到 third_party/zipmap，不安装，直接 import）
权重：``checkpoint_aff_inv.pt``（5.47 GB，HuggingFace coast01/ZipMap）

输出：每帧 camera-to-world 外参 + 内参 + 仿射不变深度；对齐到第一帧后反投影成点云。
本机实测：14 张 forward 1.52 s，中心 RMSE 1.99%（见 docs/report.md §2）。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from sota_real_3d_reconstruction.baselines_common import (
    Timer, add_code_to_path, default_out_dir, prepare_sets, report_and_save, weights_path,
)
from sota_real_3d_reconstruction.types import CameraView, ReconstructionResult
from sota_real_3d_reconstruction.viz.compose import depth_colors

METHOD = "zipmap"
DISPLAY_NAME = "ZipMap"
CONFIG = {
    "img_size": 518, "patch_size": 14, "embed_dim": 1024,
    "enable_camera": True, "enable_local_point": True, "enable_depth": True,
    "ttt_config": {"ttt_mode": True, "params": {
        "bias": True, "head_dim": 1024, "inter_multi": 2, "base_lr": 0.01,
        "muon_update_steps": 5, "use_gate_fn": True}},
    "other_config": {"use_gradient_checkpointing_local_point": False,
                     "use_gradient_checkpointing_depth": False,
                     "affine_invariant": True},
}


def load_model(device: str = "cuda"):
    from zipmap.models.ZipMap import ZipMap

    ckpt_file = weights_path("zipmap", "checkpoint_aff_inv.pt")
    model = ZipMap(**CONFIG)
    import torch
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    sd = ckpt["model"] if "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"ZipMap 权重 {ckpt_file.name}: missing={len(missing)} unexpected={len(unexpected)}")
    return model.eval().to(device)


def warmup(model, device: str = "cuda", frames: int = 2) -> None:
    """预热（不计时）：2 帧 bf16 autocast。"""
    import torch
    from zipmap.utils.load_fn import load_and_preprocess_images

    from sota_real_3d_reconstruction.paths import sample_images
    with torch.no_grad():
        warm = load_and_preprocess_images([str(p) for p in sample_images("images_lite")[:frames]]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
            model(warm)


def build_result(paths, images, pred) -> ReconstructionResult:
    """ZipMap 输出 -> 统一结果。外参对齐到第一帧（与官方 demo 一致），内参还原到原图 6220×4141。"""
    from zipmap.utils.geometry import closed_form_inverse_se3, unproject_depth_map_to_point_map
    from zipmap.utils.pose_enc import pose_encoding_to_extri_intri

    ext, intr = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
    ext = ext[0].float().cpu().numpy()
    intr = intr[0].float().cpu().numpy()
    depth = pred["depth"][0].float().cpu().numpy()
    conf = pred["depth_conf"][0].float().cpu().numpy()

    S = ext.shape[0]
    eh = np.concatenate([ext, np.zeros((S, 1, 4), dtype=ext.dtype)], axis=-2)
    eh[:, -1, -1] = 1.0
    first_inv = closed_form_inverse_se3(eh[0:1])[0]
    ext = (eh @ first_inv)[:, :3, :]
    pts = unproject_depth_map_to_point_map(depth, ext, intr)

    views = []
    sx, sy = 6220 / images.shape[-1], 4141 / images.shape[-2]           # 原图 / 网络输入
    for p, e, k in zip(paths, ext, intr):
        kk = k.copy()
        kk[0, :] *= sx
        kk[1, :] *= sy
        views.append(CameraView(
            image=str(p), width=6220, height=4141,
            intrinsics=np.vstack([kk, [0, 0, 1]]).astype(np.float64),
            extrinsics=e.astype(np.float64)))
    pp = pts.reshape(-1, 3)
    keep = np.isfinite(pp).all(1) & (conf.reshape(-1) >= 0.5)
    pp = pp[keep]
    return ReconstructionResult(method="zipmap", views=views, points=pp.astype(np.float64), colors=depth_colors(pp))


def run_zipmap(set_name: str = "all", device: str = "cuda", frames: int = 0, tag: str = "",
               out_dir: Path | None = None) -> dict:
    import torch

    add_code_to_path("zipmap")
    from zipmap.utils.load_fn import load_and_preprocess_images

    out_dir = Path(out_dir) if out_dir else default_out_dir("zipmap")
    t0 = time.perf_counter()
    model = load_model(device)
    print(f"load {time.perf_counter() - t0:.1f}s")
    warmup(model, device)

    summary = {}
    for name, paths in prepare_sets(set_name, frames).items():
        paths = [str(p) for p in paths]
        with Timer(device) as pre:                                   # 预处理（不计入 forward）
            images = load_and_preprocess_images(paths).to(device)
        with Timer(device) as fwd:
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
                    pred = model(images)
        print(f"  [{name}] 预处理 {pre.seconds:.2f}s forward {fwd.seconds:.2f}s")
        result = build_result(paths, images, pred)
        metrics = report_and_save(result, name, fwd.seconds, out_dir, tag=tag, render=not frames,
                                  metrics_name="zipmap", intrinsics=np.stack([v.intrinsics for v in result.views]),
                                  extra={"preprocess_s": round(pre.seconds, 2)})
        summary[name] = {"forward_s": fwd.seconds, "preprocess_s": pre.seconds, **metrics}
    return summary


def add_parser(sub) -> None:
    p = sub.add_parser("zipmap", help="ZipMap 位姿 + 点云（需 third_party/zipmap 与权重）")
    p.add_argument("--set", default="all", choices=["all", "images", "images_lite"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--frames", type=int, default=0, help="仅跑前 N 帧做冒烟测试")
    p.add_argument("--tag", default="", help="输出文件后缀，如 gpu")
    p.add_argument("--out", default=None, help="输出目录（默认 methods/zipmap/outputs）")
    p.set_defaults(func=lambda a: run_zipmap(a.set, a.device, a.frames, a.tag, a.out))


def run(**kwargs) -> dict:
    """注册表统一入口：等同 :func:`run_zipmap`。"""
    return run_zipmap(**kwargs)
