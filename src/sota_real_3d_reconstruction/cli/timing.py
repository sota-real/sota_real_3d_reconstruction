"""``sota-real-3d-reconstruction timing``：VGGT-Omega 纯推理计时（只计 forward，不含加载 / 预热）。"""

from __future__ import annotations

import argparse

from sota_real_3d_reconstruction.eval.timing import as_table, benchmark_vggt
from sota_real_3d_reconstruction.io import save_json
from sota_real_3d_reconstruction.paths import VGGT_CHECKPOINT, method_outputs_dir


def add_parser(sub) -> None:
    p = sub.add_parser("timing", help="VGGT-Omega 纯推理计时：预处理与 forward 分开，不含加载与预热")
    p.add_argument("--device", default="cuda")
    p.add_argument("--checkpoint", default=str(VGGT_CHECKPOINT))
    p.add_argument("--sets", default="images,images_lite")
    p.add_argument("--repeats", type=int, default=3, help="取最小值")
    p.add_argument("--json", default=None, help="结果输出路径（默认 methods/vggt_omega/outputs/timing_vggt.json）")
    p.set_defaults(func=run)


def run(args) -> None:
    sets = tuple(s.strip() for s in args.sets.split(",") if s.strip())
    summary = benchmark_vggt(args.checkpoint, args.device, sets, repeats=args.repeats)
    print("\n" + as_table(summary))
    save_json(summary, args.json or method_outputs_dir("vggt_omega") / "timing_vggt.json")
