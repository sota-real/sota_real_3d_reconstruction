"""``sota-real-3d-reconstruction report-assets``：旧版报告截图（各方案点云 + 视锥、对齐叠加、Poisson 表面）。"""

from __future__ import annotations

import argparse
from pathlib import Path

from sota_real_3d_reconstruction.eval.report_assets import render_report_assets
from sota_real_3d_reconstruction.io import load_cache
from sota_real_3d_reconstruction.paths import CACHE_FILE, SET_NAMES


def add_parser(sub) -> None:
    p = sub.add_parser("report-assets", help="旧版报告截图：final_<set>_<method>_*.png")
    p.add_argument("--sets", default="all")
    p.add_argument("--cache", default=None)
    p.add_argument("--out", default=None,
                   help="输出目录（默认各方案写 methods/<name>/outputs，对齐叠加写 outputs/report_assets）")
    p.set_defaults(func=run)


def run(args) -> None:
    sets = list(SET_NAMES) if args.sets == "all" else [s.strip() for s in args.sets.split(",") if s.strip()]
    cache = load_cache(args.cache)
    out_dir = Path(args.out) if args.out else None
    render_report_assets(cache, out_dir, sets)
