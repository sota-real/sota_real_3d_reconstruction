"""``sota-real-3d-reconstruction`` 命令行入口。

    sota-real-3d-reconstruction info             列出仓库路径与 methods/ 下的方案
    sota-real-3d-reconstruction report           汇总 methods/*/results/metrics.json → docs/metrics/raw/summary.json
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
import json
from pathlib import Path

from sota_real_3d_reconstruction import __version__


def write_summary(methods_root: Path | None = None) -> Path:
    """把各方案 ``methods/<name>/results/metrics.json`` 汇总到 ``docs/metrics/raw/summary.json``。"""
    from sota_real_3d_reconstruction.paths import metrics_dir
    from sota_real_3d_reconstruction.registry import collect_metrics

    summary = {"version": __version__, "methods": collect_metrics(methods_root)}
    target = metrics_dir() / "summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def cmd_info(_: argparse.Namespace) -> None:
    from sota_real_3d_reconstruction.paths import DATA_DIR, DOCS_DIR, PROJECT_ROOT, methods_dir
    from sota_real_3d_reconstruction.registry import list_methods

    print(f"sota_real_3d_reconstruction {__version__}")
    print(f"repo   : {PROJECT_ROOT}")
    print(f"data   : {DATA_DIR}")
    print(f"docs   : {DOCS_DIR}")
    print(f"methods: {methods_dir()}")
    methods = list_methods()
    if methods:
        for info in methods:
            print(f"  - {info.name:<16} stage={info.stage:<8} status={info.status:<11} {info.display_name}")
    else:
        print("  （尚未添加方案；在 methods/<name>/ 下创建 method.json 与 adapter.py）")


def cmd_report(_: argparse.Namespace) -> None:
    from sota_real_3d_reconstruction.paths import PROJECT_ROOT

    target = write_summary()
    print(f"wrote {target.relative_to(PROJECT_ROOT)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sota-real-3d-reconstruction", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    info = sub.add_parser("info", help="打印路径与已发现的方案")
    info.set_defaults(func=cmd_info)
    report = sub.add_parser("report", help="汇总 methods/*/results/metrics.json 到 docs/metrics/raw/summary.json")
    report.set_defaults(func=cmd_report)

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
