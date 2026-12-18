"""``sota-real-3d-reconstruction surface roi|full``：表面重建实验与同口径截图。

    roi   指定照片（默认 DSC_0636.JPG）的裁剪区域（默认管道区），比较多种方案的近景效果
    full  全场景重建（PyMeshLab Screened Poisson / Open3D TSDF），导出 GLB 与斜视截图

roi 的五列对比：原图 / 点云 / Open3D Poisson（旧） / TSDF / PyMeshLab；
``--methods`` 可加 vbgl（Open3D 0.20 VoxelBlockGrid）、rimls（已弃用，仅对照）。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

from sota_real_3d_reconstruction.geometry import bbox_diag
from sota_real_3d_reconstruction.io import load_cache, save_json
from sota_real_3d_reconstruction.metrics.surface import format_fit_line, point_to_surface_distance, surface_fit_stats
from sota_real_3d_reconstruction.paths import OUTPUT_DIR, method_outputs_dir
from sota_real_3d_reconstruction.recon.rgbd import build_rgbd, depth_intrinsics, unproject_all
from sota_real_3d_reconstruction.surface.common import keep_large_components, load_glb_mesh, recolor_mesh
from sota_real_3d_reconstruction.types import ReconstructionResult, camera_centers, view_by_name
from sota_real_3d_reconstruction.viz.camera import crop_camera, crop_mask, oblique_camera, project
from sota_real_3d_reconstruction.viz.compose import compose, to_pil
from sota_real_3d_reconstruction.viz.open3d_viz import export_glb
from sota_real_3d_reconstruction.viz.raster import render_mesh, render_points

ROI_METHODS = ("tsdf", "poisson", "meshlab", "vbgl", "rimls")
METHOD_LABELS = {
    "poisson": "Open3D Poisson (old)", "tsdf": "TSDF", "meshlab": "MeshLab Poisson (new)",
    "vbgl": "Open3D 0.20 VoxelBlockGrid", "rimls": "MeshLab 2025.7 RIMLS (deprecated)",
}
DEFAULT_CROP = (1580, 200, 3020, 2620)        # DSC_0636 管道区域（原图像素）
HERO_CROP = (1850, 700, 2750, 2300)           # 四根管道 + 阀组
# ROI 方法 -> 产物归属的方案目录（vbgl 属 tsdf，rimls 属 meshlab）
ROI_METHOD_DIRS = {"tsdf": "tsdf", "vbgl": "tsdf", "poisson": "poisson", "meshlab": "meshlab", "rimls": "meshlab"}


def add_parser(sub) -> None:
    p = sub.add_parser("surface", help="表面重建：roi（近景对比）/ full（全场景）")
    modes = p.add_subparsers(dest="mode", required=True)

    r = modes.add_parser("roi", help="照片裁剪区域的多方案近景对比")
    r.add_argument("--set", default="images_lite")
    r.add_argument("--view", default="DSC_0636.JPG", help="用于裁剪与视角的照片")
    r.add_argument("--crop", type=int, nargs=4, default=list(DEFAULT_CROP), metavar=("X0", "Y0", "X1", "Y1"))
    r.add_argument("--methods", default="tsdf,poisson,meshlab", help="逗号分隔：" + "|".join(ROI_METHODS))
    r.add_argument("--voxel", type=float, default=None, help="TSDF/VBGL 体素（世界单位），默认按管道直径自动")
    r.add_argument("--scale", type=float, default=0.42, help="裁剪区域渲染缩放")
    r.add_argument("--angle", type=float, default=38.0, help="斜视相机绕上轴旋转角度")
    r.add_argument("--radius", type=int, default=4, help="点云点元半径")
    r.add_argument("--tag", default="pipes")
    r.add_argument("--hero", action="store_true", help="同时输出管道特写三联图（原图/旧 Poisson/PyMeshLab）")
    r.add_argument("--rerender-only", action="store_true", help="不重建，只从已有 GLB 重新渲染")
    _add_mlab_args(r)
    _add_common(r)

    f = modes.add_parser("full", help="全场景 PyMeshLab / TSDF 重建")
    f.add_argument("--sets", default="images_lite", help="逗号分隔：images,images_lite")
    f.add_argument("--methods", default="meshlab", help="逗号分隔：meshlab,tsdf")
    f.add_argument("--full-voxel", type=float, default=0.01, help="全场景 TSDF 体素")
    f.add_argument("--max-triangles", type=int, default=350_000, help="超过则二次误差简化")
    _add_mlab_args(f, depth=10, spn=2.0, pw=6.0, scale=1.05, trim=0.008)
    _add_common(f)


def _add_mlab_args(p, depth=10, spn=2.0, pw=6.0, scale=1.05, trim=0.08):
    g = p.add_argument_group("PyMeshLab Screened Poisson")
    g.add_argument("--mlab-depth", type=int, default=depth)
    g.add_argument("--mlab-spn", type=float, default=spn, help="samplespernode")
    g.add_argument("--mlab-pw", type=float, default=pw, help="pointweight")
    g.add_argument("--mlab-scale", type=float, default=scale, help="包围盒扩张比")
    g.add_argument("--mlab-outlier", type=float, default=0.8, help="统计离群点阈值（0 关闭）")
    g.add_argument("--mlab-trim", type=float, default=trim, help="距离裁剪阈值（相对 bbox 对角线，0 关闭）")


def _add_common(p):
    p.add_argument("--cache", default=None)
    p.add_argument("--out", default=None,
                   help="输出根目录（默认：GLB 写 methods/<name>/outputs，共享指标/对比图写 outputs/）")
    p.set_defaults(func=run)


def mlab_kwargs(args) -> dict:
    return dict(depth=args.mlab_depth, samplespernode=args.mlab_spn, pointweight=args.mlab_pw,
                scale=args.mlab_scale, outlier_prop=args.mlab_outlier, trim_factor=args.mlab_trim,
                return_seconds=True)


def parse_methods(text: str, allowed) -> list[str]:
    methods = [m.strip() for m in text.split(",") if m.strip()]
    unknown = [m for m in methods if m not in allowed]
    if unknown:
        raise SystemExit(f"未知方案 {unknown}，可选：{allowed}")
    return methods


def auto_voxel(view, depth_in_crop: np.ndarray) -> float:
    """深度图 1 像素在该区域的实际尺度；管道约 27 个深度像素宽 -> 取 1/14 直径。"""
    px_world = float(np.median(depth_in_crop)) / depth_intrinsics(view)[0, 0]
    return float(np.clip(px_world * 27 / 14, 0.004, 0.02))


# ----------------------------------------------------------------------------- ROI
def build_roi_meshes(result, view, P, C8, crop, methods, voxel, mlab) -> dict[str, tuple]:
    """返回 {方法: (mesh, 秒)}。tsdf/vbgl/poisson 在全场景上重建，meshlab/rimls 只用 ROI 内的点。"""
    in_crop = crop_mask(P, view, crop)
    P_crop, C_crop = P[in_crop], C8[in_crop]
    zc = project(P, view.extrinsics[:3, :3], view.extrinsics[:3, 3], view.intrinsics)[2][in_crop]
    if voxel is None:
        voxel = auto_voxel(view, zc)
    print(f"  全量深度点 {len(P):,}，裁剪区域内 {in_crop.sum():,}；ROI voxel {voxel:.4f}")
    viewpos = -view.extrinsics[:3, :3].T @ view.extrinsics[:, 3]

    from sota_real_3d_reconstruction.registry import load_adapter

    meshes = {}
    if "tsdf" in methods:
        tsdf = load_adapter("tsdf")
        rgbd_views = build_rgbd(result)
        t = time.time()
        mesh = tsdf.tsdf_mesh(rgbd_views, *tsdf.tsdf_bounds(P_crop, scale=1.6), voxel)
        meshes["tsdf"] = (mesh, time.time() - t)
    if "poisson" in methods:
        t = time.time()
        meshes["poisson"] = (load_adapter("poisson").optimized_poisson_mesh(result), time.time() - t)
    if "meshlab" in methods:
        meshes["meshlab"] = load_adapter("meshlab").mlab_poisson(P_crop, C_crop, viewpos, **mlab)
    if "vbgl" in methods:
        meshes["vbgl"] = load_adapter("tsdf").voxel_block_grid_mesh(result, voxel=voxel)
    if "rimls" in methods:
        t = time.time()
        meshes["rimls"] = (load_adapter("meshlab").rimls_mesh(P_crop, C_crop, viewpos), time.time() - t)
    for name, (mesh, sec) in meshes.items():
        print(f"  {METHOD_LABELS[name]}: {sec:.1f}s {len(mesh.vertices):,}v / {len(mesh.triangles):,}f")
    return meshes


def fit_stats(meshes: dict, P: np.ndarray, P_crop: np.ndarray, span: float) -> dict:
    out = {}
    for name, (mesh, sec) in meshes.items():
        d_crop = point_to_surface_distance(mesh, P_crop)
        d_all = point_to_surface_distance(mesh, P[np.random.default_rng(0).choice(len(P), min(200_000, len(P)), replace=False)])
        stats = {"seconds": round(sec, 2), "verts": len(mesh.vertices), "faces": len(mesh.triangles),
                 "crop_median_pct": float(np.median(d_crop) / span * 100),
                 "crop_p90_pct": float(np.percentile(d_crop, 90) / span * 100),
                 "all_median_pct": float(np.median(d_all) / span * 100),
                 "all_p90_pct": float(np.percentile(d_all, 90) / span * 100)}
        out[name] = stats
        print(f"  点->表面距离 {METHOD_LABELS[name]}: 区域中位 {stats['crop_median_pct']:.2f}% "
              f"p90 {stats['crop_p90_pct']:.2f}% | 全局中位 {stats['all_median_pct']:.2f}% "
              f"p90 {stats['all_p90_pct']:.2f}%  (轨迹跨度 {span:.3f})")
    return out


def roi_glb_path(name: str, args, out: Path | None) -> Path:
    filename = f"surface_{args.set}_{name}_{args.tag}.glb"
    if out is not None:
        return out / filename
    return method_outputs_dir(ROI_METHOD_DIRS[name]) / filename


def run_roi(args) -> None:
    methods = parse_methods(args.methods, ROI_METHODS)
    out = Path(args.out) if args.out else None
    shared_out = out if out is not None else OUTPUT_DIR
    assets = shared_out / "report_assets"
    assets.mkdir(parents=True, exist_ok=True)
    result = load_cache(args.cache)[args.set]["vggt"]
    view = view_by_name(result, args.view)
    print(f"[{args.set}] 视角 {args.view}, 裁剪 {args.crop}")
    P, C8, _ = unproject_all(result)
    span = bbox_diag(result.points)

    if args.rerender_only:
        meshes = {}
        for name in methods:
            glb = roi_glb_path(name, args, out)
            if glb.exists():
                meshes[name] = (load_glb_mesh(glb), float("nan"))
        print("  从 GLB 重新加载:", ", ".join(meshes))
    else:
        meshes = build_roi_meshes(result, view, P, C8, tuple(args.crop), methods, args.voxel, mlab_kwargs(args))
        for name, (mesh, _) in meshes.items():
            glb = roi_glb_path(name, args, out)
            glb.parent.mkdir(parents=True, exist_ok=True)
            export_glb(result, glb, mesh, include_points=False, include_frustums=False)
        save_json(fit_stats(meshes, P, P[crop_mask(P, view, tuple(args.crop))], span),
                  shared_out / f"surface_roi_{args.tag}_metrics.json")

    # 图 1：照片相机视角裁剪区域
    R, t, K, W, H = crop_camera(view, tuple(args.crop), args.scale)
    photo = Image.open(view.image).convert("RGB").crop(tuple(args.crop)).resize((W, H), Image.LANCZOS)
    panels = [(photo, "Original photo (crop)"),
              (to_pil(render_points(P, C8, R, t, K, W, H, radius=args.radius)), "VGGT-Omega point cloud")]
    panels += [(to_pil(render_mesh(mesh, R, t, K, W, H)), METHOD_LABELS[name])
               for name, (mesh, _) in meshes.items() if name != "rimls"]
    compose(panels, assets / f"{args.tag}_view_compare.png")

    # 图 2：斜视近景
    Rv, tv, Kv, Wv, Hv = oblique_camera(view, P[crop_mask(P, view, tuple(args.crop))], args.angle)
    panels = [(to_pil(render_points(P, C8, Rv, tv, Kv, Wv, Hv, radius=args.radius)), "VGGT-Omega point cloud")]
    panels += [(to_pil(render_mesh(mesh, Rv, tv, Kv, Wv, Hv)), METHOD_LABELS[name])
               for name, (mesh, _) in meshes.items()]
    compose(panels, assets / f"{args.tag}_closeup_compare.png")

    # 图 3：管道特写三联图
    if args.hero and {"poisson", "meshlab"} <= set(meshes):
        R, t, K, W, H = crop_camera(view, HERO_CROP, 0.62)
        photo = Image.open(view.image).convert("RGB").crop(HERO_CROP).resize((W, H), Image.LANCZOS)
        compose([(photo, "Original photo"),
                 (to_pil(render_mesh(meshes["poisson"][0], R, t, K, W, H)), "Open3D Poisson (old)"),
                 (to_pil(render_mesh(meshes["meshlab"][0], R, t, K, W, H)), "MeshLab Screened Poisson (PyMeshLab 2025.7)")],
                assets / f"{args.tag}_hero_compare.png")


# ----------------------------------------------------------------------------- 全场景
def build_full_meshes(result: ReconstructionResult, methods, mlab, full_voxel, max_triangles) -> dict[str, tuple]:
    P, C8, _ = unproject_all(result)
    centers = camera_centers(result)
    d_cam = np.linalg.norm(P - centers.mean(0), axis=1)
    keep = d_cam <= np.percentile(d_cam, 99.5)
    P, C8 = P[keep], C8[keep]
    diag = bbox_diag(P)
    print(f"  点数 {len(P):,}, bbox 对角 {diag:.2f}, trim {mlab['trim_factor'] * diag:.3f}", flush=True)

    from sota_real_3d_reconstruction.registry import load_adapter

    meshes = {}
    if "meshlab" in methods:
        mesh, sec = load_adapter("meshlab").mlab_poisson(P, C8, centers[0], **mlab)
        keep_large_components(mesh, min_area_frac=0.01)
        if len(mesh.triangles) > max_triangles:
            mesh = mesh.simplify_quadric_decimation(max_triangles)
            recolor_mesh(mesh, P, C8)
        mesh.compute_vertex_normals()
        meshes["meshlab"] = (mesh, sec)
        print(f"  PyMeshLab: {sec:.0f}s -> {len(mesh.vertices):,}v / {len(mesh.triangles):,}f", flush=True)
    if "tsdf" in methods:
        tsdf = load_adapter("tsdf")
        t = time.time()
        meshes["tsdf"] = (tsdf.tsdf_mesh(build_rgbd(result), *tsdf.tsdf_bounds(P, padding=0.2), full_voxel), time.time() - t)
        print(f"  TSDF voxel {full_voxel}: {meshes['tsdf'][1]:.1f}s -> "
              f"{len(meshes['tsdf'][0].vertices):,}v", flush=True)
    return meshes, P


def run_full(args) -> None:
    methods = parse_methods(args.methods, ("meshlab", "tsdf"))
    out = Path(args.out) if args.out else None
    if out is not None:
        (out / "report_assets").mkdir(parents=True, exist_ok=True)
    cache = load_cache(args.cache)
    for set_name in [s.strip() for s in args.sets.split(",") if s.strip()]:
        result = cache[set_name]["vggt"]
        print(f"[{set_name}]")
        meshes, P = build_full_meshes(result, methods, mlab_kwargs(args), args.full_voxel, args.max_triangles)
        span = bbox_diag(result.points)
        for name, (mesh, sec) in meshes.items():
            if out is not None:
                glb = out / f"surface_{set_name}_{name}_full.glb"
                png = out / "report_assets" / f"{name}_{set_name}_full.png"
                json_path = out / f"surface_full_{set_name}_{name}.json"
            else:
                method_out = method_outputs_dir(name)
                glb = method_out / f"surface_{set_name}_{name}_full.glb"
                png = method_out / "report_assets" / f"{name}_{set_name}_full.png"
                json_path = method_out / f"surface_full_{set_name}_{name}.json"
            glb.parent.mkdir(parents=True, exist_ok=True)
            export_glb(result, glb, mesh, include_points=False, include_frustums=False)
            stats = surface_fit_stats(mesh, P, span)
            print("  " + format_fit_line(name, stats))
            Rv, tv, Kv, Wv, Hv = oblique_camera(result.views[0], P, 30.0, dist=1.25, W=1400, H=900)
            png.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray((render_mesh(mesh, Rv, tv, Kv, Wv, Hv) * 255).astype(np.uint8)).save(png)
            save_json({"set": set_name, "method": name, "points": len(P), **stats, "seconds": round(sec, 1)},
                      json_path)


def run(args) -> None:
    {"roi": run_roi, "full": run_full}[args.mode](args)
