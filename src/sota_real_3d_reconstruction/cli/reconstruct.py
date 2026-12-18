"""``sota-real-3d-reconstruction reconstruct``：VGGT-Omega / COLMAP 统一重建、Open3D 渲染、GLB 导出。"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from sota_real_3d_reconstruction.paths import DATA_DIR, SET_NAMES, VGGT_CHECKPOINT, method_outputs_dir, sample_images
from sota_real_3d_reconstruction.types import ReconstructionResult
from sota_real_3d_reconstruction.viz.open3d_viz import export_glb, render_open3d


def add_parser(sub) -> None:
    p = sub.add_parser("reconstruct", help="VGGT-Omega / COLMAP 重建 + 截图 + GLB")
    p.add_argument("--images", nargs="*", default=None, help="图像路径；默认 data/images/")
    p.add_argument("--set", default="images", choices=SET_NAMES, help="使用某个内置数据集")
    p.add_argument("--method", choices=["both", "vggt", "colmap"], default="both")
    p.add_argument("--checkpoint", default=str(VGGT_CHECKPOINT))
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:0")
    p.add_argument("--screenshot", default=None, help="截图路径（两种方法会加方法名后缀）")
    p.add_argument("--frustum-scale", type=float, default=None, help="视锥体深度（默认按点云尺度自动估计）")
    p.add_argument("--surface", action="store_true", help="做 Open3D Poisson 表面重建（网格加入渲染）")
    p.add_argument("--poisson-depth", type=int, default=9)
    p.add_argument("--glb", nargs="?", const="auto", default=None, help="导出 GLB；不带值时自动命名")
    p.add_argument("--no-glb-points", action="store_true", help="GLB 里只放表面网格和视锥体")
    p.add_argument("--no-show", action="store_true", help="只构建 / 截图，不打开交互窗口")
    p.set_defaults(func=run)


def resolve_images(args) -> list[Path]:
    if args.images:
        return [Path(p) for p in args.images]
    if args.set:
        return sample_images(args.set)
    return sorted(p for p in DATA_DIR.joinpath("images").glob("*")) or []


def run(args) -> None:
    from sota_real_3d_reconstruction.registry import load_adapter

    images = [str(p) for p in resolve_images(args)]
    if not images:
        raise SystemExit(f"没有图像可处理，数据目录为空: {DATA_DIR / 'images'}")
    print(f"场景图像: {len(images)} 张（{Path(images[0]).parent}）")
    if len(images) > 12:
        print("  提示: 帧数较多时显存占用会明显增加（见 README）")

    results: dict[str, ReconstructionResult] = {}
    if args.method in ("both", "vggt"):
        print("\n[VGGT-Omega] 前馈推理 ...")
        start = time.perf_counter()
        results["vggt"] = load_adapter("vggt_omega").reconstruct_with_vggt(
            images, checkpoint=args.checkpoint, device=args.device)
        print(f"  完成，用时 {time.perf_counter() - start:.1f}s（含加载与预处理，非报告计时口径）")
    if args.method in ("both", "colmap"):
        print("\n[COLMAP] 增量式 SfM ...")
        start = time.perf_counter()
        results["colmap"] = load_adapter("colmap").reconstruct_with_colmap(images)
        print(f"  完成，用时 {time.perf_counter() - start:.1f}s")

    for name, result in results.items():
        print(f"\n{'-' * 60}\n{result.summary()}")
        mesh = None
        if args.surface:
            print(f"[{name}] Open3D Poisson 表面重建（depth={args.poisson_depth}）...")
            start = time.perf_counter()
            mesh = load_adapter("poisson").poisson_mesh(result, poisson_depth=args.poisson_depth)
            print(f"  完成，用时 {time.perf_counter() - start:.1f}s")
        if args.glb is not None:
            glb_path = Path(args.glb)
            if glb_path == Path("auto"):
                method_name = {"vggt": "vggt_omega", "colmap": "colmap"}[name]
                glb_path = method_outputs_dir(method_name) / f"reconstruction_{name}.glb"
                glb_path.parent.mkdir(parents=True, exist_ok=True)
            elif glb_path.suffix.lower() != ".glb":
                glb_path = glb_path.with_suffix(".glb")
            print(f"[{name}] 导出 GLB ...")
            export_glb(result, glb_path, mesh=mesh, include_points=not args.no_glb_points)
        screenshot = None
        if args.screenshot:
            path = Path(args.screenshot)
            screenshot = path.with_name(f"{path.stem}_{name}{path.suffix or '.png'}")
        render_open3d(result, mesh=mesh, frustum_depth=args.frustum_scale, screenshot=screenshot,
                      show=not args.no_show)
