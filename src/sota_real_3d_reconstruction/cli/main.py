"""``sota-real-3d-reconstruction`` 命令行入口。

    sota-real-3d-reconstruction reconstruct      VGGT-Omega / COLMAP 重建 + 截图 + GLB
    sota-real-3d-reconstruction evaluate         构建重建缓存并计算位姿/点云指标（含 --stability）
    sota-real-3d-reconstruction timing           VGGT-Omega 纯推理计时（不含加载/预热）
    sota-real-3d-reconstruction calibration      相机标定（内参）对比表；导出 Any3R 用的 COLMAP 标定
    sota-real-3d-reconstruction surface          表面重建：roi（管道近景对比）/ full（全场景）
    sota-real-3d-reconstruction compare          跨方案统一口径对比图
    sota-real-3d-reconstruction baseline         ZipMap / ABot-Recon / GLUEMAP / DA3 适配器
    sota-real-3d-reconstruction report-assets    旧版报告截图（各方案点云 + 视锥 + Poisson 表面）
"""

from __future__ import annotations

import argparse

from sota_real_3d_reconstruction import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sota-real-3d-reconstruction", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    from sota_real_3d_reconstruction.cli import baseline, calibration, compare, evaluate, reconstruct, report_assets, surface, timing
    for module in (reconstruct, evaluate, timing, calibration, surface, compare, baseline, report_assets):
        module.add_parser(sub)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
