"""``sota-real-3d-reconstruction evaluate``：构建重建缓存（VGGT-Omega / COLMAP）并计算统一指标。"""

from __future__ import annotations

import argparse
from pathlib import Path

from sota_real_3d_reconstruction.eval.runner import build_cache, evaluate_cache, print_table, stability_check
from sota_real_3d_reconstruction.io import save_json
from sota_real_3d_reconstruction.paths import CACHE_FILE, OUTPUT_DIR, SET_NAMES


def add_parser(sub) -> None:
    p = sub.add_parser("evaluate", help="构建重建缓存并计算位姿/点云指标（以 14 张 COLMAP 为参考）")
    p.add_argument("--sets", default="all", help="逗号分隔：images,images_lite（默认 all；images 提供参考重建）")
    p.add_argument("--device", default="auto")
    p.add_argument("--rebuild", action="store_true", help="忽略已有缓存重新跑")
    p.add_argument("--cache", default=None, help=f"缓存路径（默认 {CACHE_FILE}）")
    p.add_argument("--json", default=None, help="指标输出路径（默认 outputs/metrics.json）")
    p.add_argument("--stability", action="store_true", help="同时做 COLMAP 重复运行稳定性检查")
    p.set_defaults(func=run)


def run(args) -> None:
    sets = list(SET_NAMES) if args.sets == "all" else [s.strip() for s in args.sets.split(",") if s.strip()]
    cache_file = Path(args.cache) if args.cache else CACHE_FILE
    if args.rebuild and cache_file.is_file():
        cache_file.unlink()
    cache = build_cache(set_names=sets, device=args.device, cache_file=cache_file)
    metrics = evaluate_cache(cache, out_json=Path(args.json) if args.json else OUTPUT_DIR / "metrics.json")
    print_table(metrics)
    if args.stability:
        records = stability_check(cache, set_name="images_lite", device=args.device)
        save_json(records, OUTPUT_DIR / "stability.json")
