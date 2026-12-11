"""``sota-real-3d-reconstruction calibration``：相机标定（内参）对比表，并导出 Any3R 用的 COLMAP 标定文件。"""

from __future__ import annotations

import argparse
from pathlib import Path

from sota_real_3d_reconstruction.io import load_cache, load_cloud_dict, save_json
from sota_real_3d_reconstruction.metrics.pose import pose_metrics, reference_index
from sota_real_3d_reconstruction.paths import OUTPUT_DIR, sample_images
from sota_real_3d_reconstruction.types import ReconstructionResult

LABELS = {"vggt": "VGGT-Omega", "colmap": "COLMAP", "zipmap": "ZipMap", "abot": "ABot-Recon",
          "gluemap": "GLUEMAP", "da3": "DA3", "any3r": "Any3R"}
REF_KEY = "images/colmap"


def add_parser(sub) -> None:
    p = sub.add_parser("calibration", help="相机标定（内参）对比表；可导出 Any3R 的 COLMAP 标定文件")
    p.add_argument("--cache", default=None)
    p.add_argument("--clouds", nargs="*", default=None,
                   help="基线 cloud_*.npz 目录（带 intrinsics 的会被纳入，默认 outputs/clouds 与 outputs/report_assets）")
    p.add_argument("--json", default=None, help="输出 JSON（默认 outputs/calibration.json）")
    p.add_argument("--export-any3r", nargs="?", const="auto", default=None,
                   help="导出 Any3R cameras.json（默认 outputs/colmap_cameras.json）")
    p.add_argument("--refresh-colmap", action="store_true",
                   help="重新跑 14 张 COLMAP 以取得畸变系数（旧缓存只有 K），结果保留在 outputs/colmap_sparse")
    p.set_defaults(func=run)


def _npz_rows(cloud_dirs: list[Path]) -> dict[str, dict]:
    """从基线 npz 中取内参。文件名格式 ``cloud_<method>_<set>[_<tag>].npz``。"""
    from sota_real_3d_reconstruction.metrics.intrinsics import method_intrinsics
    from sota_real_3d_reconstruction.paths import SET_NAMES

    rows = {}
    for directory in cloud_dirs:
        for path in sorted(Path(directory).glob("cloud_*_*.npz")):
            data = load_cloud_dict(path)
            if "intrinsics" not in data:
                continue
            stem = path.stem[len("cloud_"):]
            method, rest = stem.split("_", 1)
            set_name = next((s for s in sorted(SET_NAMES, key=len, reverse=True)
                             if rest == s or rest.startswith(s + "_")), rest)
            tag = rest[len(set_name):].lstrip("_")
            if method == "any3r":
                source = "输入（猜测视场）" if tag == "fov" else "输入（COLMAP 标定）"
            else:
                source = "模型预测"
            label = f"{LABELS.get(method, method)} · {set_name}" + (f" · {tag}" if tag else "")
            rows[f"{path.parent.name}/{stem}"] = method_intrinsics(
                data["intrinsics"], int(data["width"]), int(data["height"]), label, source)
    return rows


def run(args) -> None:
    from sota_real_3d_reconstruction.metrics.intrinsics import export_any3r_cameras, format_calibration_table, result_intrinsics, with_reference_error

    cache = load_cache(args.cache)
    rows = {}
    for set_name, bucket in cache.items():
        for method, result in bucket.items():
            if not isinstance(result, ReconstructionResult):
                continue
            label = "COLMAP（14 张，参考）" if f"{set_name}/{method}" == REF_KEY else f"{LABELS.get(method, method)} · {set_name}"
            rows[f"{set_name}/{method}"] = result_intrinsics(result, label)
    rows.update(_npz_rows([Path(d) for d in args.clouds] if args.clouds else [OUTPUT_DIR / "clouds", OUTPUT_DIR / "report_assets"]))

    table = with_reference_error(rows, REF_KEY)
    print("\n" + format_calibration_table(table, REF_KEY) + "\n")
    save_json(table, args.json or OUTPUT_DIR / "calibration.json")

    ref = cache["images"]["colmap"]
    if args.export_any3r is not None:
        target = Path(args.export_any3r) if args.export_any3r != "auto" else OUTPUT_DIR / "colmap_cameras.json"
        if args.refresh_colmap or ref.views[0].camera_model is None:
            from sota_real_3d_reconstruction.recon import reconstruct_with_colmap
            print("重新运行 14 张 COLMAP 以取得完整相机模型（含畸变）...")
            fresh = reconstruct_with_colmap([str(p) for p in sample_images("images")],
                                            workspace=OUTPUT_DIR / "colmap_sparse")
            pm = pose_metrics(fresh, ref, reference_index(ref))
            print(f"  与缓存参考的一致性：中心 {pm['center_rmse_pct']:.3f}% 旋转 {pm['rotation_mean_deg']:.3f}°  "
                  f"焦距均值 {result_intrinsics(fresh)['fx_mean']:.1f} vs {result_intrinsics(ref)['fx_mean']:.1f} px")
            export_any3r_cameras(fresh, target)
        else:
            export_any3r_cameras(ref, target)
