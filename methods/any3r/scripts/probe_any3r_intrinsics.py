#!/usr/bin/env python3
"""探针：Any3R 到底能不能自己给出内参？

Any3R 的相机头继承自 VGGT-Omega（`_vggt_omega/models/heads/camera_head.py` 会输出 fov_h / fov_w），
但上游 README 明确写「Any3R 使用给定的光线场，不估计内参」。本脚本用实测回答这个问题：
把 `pred["pose_enc"][:, 7:9]` 解码成视场角，与输入标定（或猜测值）对比。

    PYTHONPATH=src python methods/any3r/scripts/probe_any3r_intrinsics.py [--frames 14]

输出：`methods/any3r/outputs/any3r_intrinsics_probe.json`，并把结果打印成表。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "src"))

from sota_real_3d_reconstruction.paths import method_outputs_dir, sample_images  # noqa: E402
from sota_real_3d_reconstruction.registry import load_adapter  # noqa: E402


def probe(device: str = "cuda", frames: int = 0, size: int = 512) -> dict:
    adapter = load_adapter("any3r")
    build_cameras, load_model, prepare = adapter.build_cameras, adapter.load_model, adapter.prepare
    paths = [str(p) for p in sample_images("images")]
    if frames:
        paths = paths[:frames]
    model = load_model(device=device)
    rows = {}
    for mode, kwargs in (("colmap", {}), ("fov", {"hfov_deg": 84.0})):
        cams = build_cameras(mode, paths, method_outputs_dir("colmap") / "colmap_cameras.json", **kwargs)
        views = prepare(paths, cams, size, device)
        pred = model.infer(views.images, views.rays)
        enc = pred["pose_enc"].float().cpu().numpy()          # (S,9): t, quat, fov_h, fov_w（弧度）
        h, w = views.images.shape[-2:]
        cam = views.cameras[0]
        rows[mode] = {
            "predicted_fov_h_deg": float(np.degrees(enc[:, 7]).mean()),
            "predicted_fov_w_deg": float(np.degrees(enc[:, 8]).mean()),
            "predicted_fov_h_std_deg": float(np.degrees(enc[:, 7]).std()),
            "input_fov_h_deg": float(np.degrees(2 * np.arctan(h / 2 / cam.fy))),
            "input_fov_w_deg": float(np.degrees(2 * np.arctan(w / 2 / cam.fx))),
            "canvas_hw": [int(h), int(w)],
        }
        r = rows[mode]
        print(f"[{mode}] 模型输出 fov_h {r['predicted_fov_h_deg']:.2f}° ± {r['predicted_fov_h_std_deg']:.2f}  "
              f"fov_w {r['predicted_fov_w_deg']:.2f}°   |   输入标定 fov_h {r['input_fov_h_deg']:.2f}°  "
              f"fov_w {r['input_fov_w_deg']:.2f}°")
    return {"frames": len(paths), "size": size, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--frames", type=int, default=0, help="只用前 N 帧（0 = 全部 14 张）")
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()
    result = probe(args.device, args.frames, args.size)
    out = method_outputs_dir("any3r") / "any3r_intrinsics_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print("->", out)


if __name__ == "__main__":
    main()
