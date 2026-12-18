#!/usr/bin/env python3
"""NKSR 表面重建（独立环境脚本）。

NKSR 的 wheel 只支持 torch 2.0.0+cu118，与主环境 ABI 不兼容，因此不能走 ``sota-real-3d-reconstruction`` 入口，
而是在独立的 Python 3.10 环境里直接运行本脚本（环境搭建见 docs/baselines.md）：

    PYTHONPATH=src .venv-nksr/bin/python methods/nksr/scripts/run_nksr.py --set images_lite [--voxel 0.01 | --detail 2.0]

输入：重建缓存 ``outputs/cache/recon_cache.pkl`` 中该数据集的 VGGT-Omega 点云；
输出（默认写 ``methods/nksr/outputs/``）：``surface_nksr_<set>.glb``、``report_assets/nksr_<set>_full.png``、
``nksr_metrics_<set>.json``。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from sota_real_3d_reconstruction.io import load_cache  # noqa: E402
from sota_real_3d_reconstruction.paths import CACHE_FILE, method_outputs_dir  # noqa: E402
from sota_real_3d_reconstruction.recon.rgbd import unproject_all  # noqa: E402
from sota_real_3d_reconstruction.registry import load_adapter  # noqa: E402
from sota_real_3d_reconstruction.viz.camera import oblique_camera  # noqa: E402
from sota_real_3d_reconstruction.viz.open3d_viz import export_glb  # noqa: E402
from sota_real_3d_reconstruction.viz.raster import render_mesh  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="images_lite")
    ap.add_argument("--cache", default=str(CACHE_FILE))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--voxel", type=float, default=0.0, help="体素边长（归一化坐标），0=按 detail 自动")
    ap.add_argument("--detail", type=float, default=2.0)
    ap.add_argument("--out", default=str(method_outputs_dir("nksr")))
    args = ap.parse_args()

    nksr_mesh = load_adapter("nksr").nksr_mesh
    out = Path(args.out)
    (out / "report_assets").mkdir(parents=True, exist_ok=True)
    res = load_cache(args.cache)[args.set]["vggt"]
    P = res.points.astype(np.float32)
    C8 = res.colors if res.colors is not None and len(res.colors) == len(P) else None
    print(f"[{args.set}] {len(P):,} 点")

    mesh, seconds, info = nksr_mesh(P, C8, voxel=args.voxel, detail=args.detail, device=args.device)
    print(f"  sdf {info['sdf_s']:.1f}s + marching cubes {info['mc_s']:.1f}s -> {len(mesh.vertices):,}v / {len(mesh.triangles):,}f")
    glb = export_glb(res, out / f"surface_nksr_{args.set}.glb", mesh, include_points=False, include_frustums=False)

    # 点 -> 表面距离 + 斜视截图
    from sota_real_3d_reconstruction.metrics.surface import surface_fit_stats
    from sota_real_3d_reconstruction.geometry import bbox_diag

    stats = surface_fit_stats(mesh, P, bbox_diag(res.points))
    print(f"  点->表面 中位 {stats['median_pct']:.2f}% p90 {stats['p90_pct']:.2f}%")
    Pv, _, _ = unproject_all(res)
    Rv, tv, Kv, Wv, Hv = oblique_camera(res.views[0], Pv, 30.0, dist=1.25, W=1400, H=900)
    Image.fromarray((render_mesh(mesh, Rv, tv, Kv, Wv, Hv) * 255).astype(np.uint8)).save(
        out / "report_assets" / f"nksr_{args.set}_full.png")

    record = {"set": args.set, "points": len(P), "seconds": round(seconds, 1), **info, **stats,
              "glb": str(glb), "size_mb": round(glb.stat().st_size / 1e6, 1)}
    (out / f"nksr_metrics_{args.set}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
    print(json.dumps(record, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
