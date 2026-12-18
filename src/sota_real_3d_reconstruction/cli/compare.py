"""``sota-real-3d-reconstruction compare``：跨方案统一口径对比图（同对齐、同配色、同虚拟相机）。"""

from __future__ import annotations

import argparse
from pathlib import Path

from sota_real_3d_reconstruction.io import load_cache
from sota_real_3d_reconstruction.paths import CACHE_FILE, OUTPUT_DIR, SET_NAMES, all_method_outputs_dirs
from sota_real_3d_reconstruction.viz.unified import unified_compare


def add_parser(sub) -> None:
    p = sub.add_parser("compare", help="统一口径对比图：VGGT-Omega / COLMAP / ZipMap / ABot / GLUEMAP / DA3")
    p.add_argument("--sets", default="all", help="逗号分隔：images,images_lite（默认 all）")
    p.add_argument("--cache", default=None, help=f"重建缓存（默认 {CACHE_FILE}）")
    p.add_argument("--clouds", default=None, nargs="*",
                   help="方案 cloud_<method>_<set>.npz 所在目录（默认 outputs/clouds、outputs/report_assets 与各 methods/<name>/outputs）")
    p.add_argument("--out", default=None, help="输出目录（默认 outputs/report_assets）")
    p.set_defaults(func=run)


def default_cloud_dirs() -> list[Path]:
    dirs = [OUTPUT_DIR / "clouds", OUTPUT_DIR / "report_assets"]
    for out in all_method_outputs_dirs():
        dirs += [out, out / "clouds", out / "report_assets"]
    return dirs


def run(args) -> None:
    sets = list(SET_NAMES) if args.sets == "all" else [s.strip() for s in args.sets.split(",") if s.strip()]
    cache = load_cache(args.cache)
    cloud_dirs = [Path(d) for d in args.clouds] if args.clouds else default_cloud_dirs()
    out_dir = Path(args.out) if args.out else OUTPUT_DIR / "report_assets"
    for set_name in sets:
        unified_compare(set_name, cache, out_dir, cloud_dirs)
