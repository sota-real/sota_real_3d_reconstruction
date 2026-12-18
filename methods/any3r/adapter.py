"""Any3R：Feedforward 3D Reconstruction from Any Camera Type（arXiv 2610.36150，2026-10）。

VGGT-Omega 的微调版（1.15 B）：把位置编码与训练损失都条件在「光线场」上，从而一套权重支持任意中心相机
（针孔 / 鱼眼 / 全景可混用）。与 VGGT-Omega 的关键差别：**相机内参是输入而不是输出**，
因此本适配器提供两种标定输入做对照：

    camera="colmap"  用 COLMAP 标定（metrics/intrinsics.export_any3r_cameras 导出的 cameras.json）—— 标定可得时的上限
    camera="fov"     只猜一个水平视场角（针孔），模拟「没有任何标定、EXIF 也被抹掉」的场合

代码：<https://github.com/Jingong-Chen/Any3R>（clone 到 third_party/Any3R，自带依赖，无需安装）
权重：HuggingFace ``Jingong/Any3R``（4.58 GB）；本机放在 ``/home/hrzn/D/models/pipline_3D/Any3R``。

API：``Any3R.from_pretrained(dir)``；``prepare_views(images, cameras, size)`` -> ``Views``；
``model.infer(views.images, views.rays)`` -> ``depth``（沿光线的距离）、``depth_conf``、``camera_poses``（c2w，
第一帧坐标系）、``world_points``。注意：这里**不做 EXIF 旋转**，保持与 VGGT-Omega / COLMAP 相同的像素网格。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

from sota_real_3d_reconstruction.baselines_common import (
    Timer, add_code_to_path, default_out_dir, prepare_sets, report_and_save, weights_path,
)
from sota_real_3d_reconstruction.io import load_json
from sota_real_3d_reconstruction.paths import method_outputs_dir
from sota_real_3d_reconstruction.types import CameraView, ReconstructionResult

METHOD = "any3r"
DISPLAY_NAME = "Any3R"
CONF_PERCENTILE = 20           # 置信度低于 20 分位的像素丢弃
MAX_POINTS = 2_500_000         # 导出点云预算（14 张 512 输入约 240 万有效像素）
CAMERA_MODES = ("colmap", "fov")
CONFIG = {
    "conf_percentile": CONF_PERCENTILE,
    "max_points": MAX_POINTS,
    "camera_modes": list(CAMERA_MODES),
    "default_camera": "colmap",
    "size": 512,
}


def hfov_to_vfov(hfov_deg: float, width: int, height: int) -> float:
    """Any3R 的 ``from_fov`` 以图像**高度**方向的视场角为准，这里从更直观的水平视场角换算。"""
    return float(np.degrees(2 * np.arctan(np.tan(np.radians(hfov_deg) / 2) * height / width)))


def load_images(paths) -> list[np.ndarray]:
    """原图 RGB（uint8）。不做 EXIF 旋转，保证与其他方法共用同一像素网格。"""
    return [np.asarray(Image.open(p).convert("RGB")) for p in paths]


def build_cameras(camera: str, paths, calib_json: str | Path | None, hfov_deg: float = 60.0):
    """每个视图一个 any3r.cameras.CameraModel（在原图分辨率上标定，prepare_views 会自动缩放）。"""
    from any3r import cameras

    if camera == "colmap":
        if not calib_json:
            raise ValueError("camera=colmap 需要标定文件（sota-real-3d-reconstruction calibration --export-any3r 生成）")
        spec = load_json(calib_json)["cameras"]
        missing = [Path(p).name for p in paths if Path(p).name not in spec]
        if missing:
            raise KeyError(f"标定文件里没有这些图像: {missing[:5]}")
        return [cameras.from_colmap(c["model"], c["width"], c["height"], c["params"])
                for c in (spec[Path(p).name] for p in paths)]
    if camera == "fov":
        w, h = Image.open(paths[0]).size
        vfov = hfov_to_vfov(hfov_deg, w, h)
        print(f"  无标定：按针孔 + 水平视场 {hfov_deg:.1f}°（垂直 {vfov:.1f}°）猜测")
        return [cameras.from_fov("pinhole", w, h, fov_deg=vfov) for _ in paths]
    raise ValueError(f"未知相机输入模式 {camera!r}，可选 {CAMERA_MODES}")


def prepare(paths, cams, size: int, device: str = "cuda"):
    """预处理：读图 / 缩放到长边 size / 计算光线场 / 拼到同一画布，并搬到 GPU。"""
    from any3r.io import prepare_views

    views = prepare_views(load_images(paths), cams, size=size, names=[Path(p).name for p in paths])
    views.images = views.images.to(device)
    views.rays = views.rays.to(device)
    return views


def load_model(weights: str | Path | None = None, device: str = "cuda"):
    add_code_to_path("Any3R")
    from any3r import Any3R

    weights = Path(weights) if weights else weights_path("Any3R")
    if not (weights / "model.safetensors").is_file():
        raise FileNotFoundError(f"找不到 {weights / 'model.safetensors'}（先运行 /home/hrzn/D/models/pipline_3D/Any3R/download.sh）")
    t0 = time.perf_counter()
    model = Any3R.from_pretrained(str(weights)).to(device).eval()
    print(f"Any3R 权重加载 {time.perf_counter() - t0:.1f}s（不计入）：{weights}")
    return model


def build_result(paths, views, pred, cams, orig_size: tuple[int, int], conf_percentile: float = CONF_PERCENTILE,
                 max_points: int = MAX_POINTS) -> ReconstructionResult:
    """Any3R 输出 -> 统一结果。

    - 位姿：c2w（第一帧坐标系）-> w2c；内参：针孔标称焦距换回原图像素（畸变模型只用其 fx/fy/cx/cy）
    - 深度：Any3R 给的是沿光线的**距离**，这里乘以光线 z 分量换成本项目约定的 z 深度
    - 点云：``world_points`` 按置信度分位过滤后（最多 max_points 点），颜色取缩放后的输入图
    """
    import torch

    depth = pred["depth"].detach().cpu().numpy() if torch.is_tensor(pred["depth"]) else pred["depth"]
    conf = pred["depth_conf"].detach().cpu().numpy() if torch.is_tensor(pred["depth_conf"]) else pred["depth_conf"]
    world = pred["world_points"].detach().cpu().numpy() if torch.is_tensor(pred["world_points"]) else pred["world_points"]
    c2w = pred["camera_poses"].detach().cpu().numpy() if torch.is_tensor(pred["camera_poses"]) else pred["camera_poses"]
    images = views.images.detach().cpu().numpy()
    rays = views.rays.detach().cpu().numpy()

    W0, H0 = orig_size
    out_views, pts, cols = [], [], []
    for i, p in enumerate(paths):
        t, l, h, w = views.boxes[i]
        d = depth[i, t:t + h, l:l + w, 0]
        c = conf[i, t:t + h, l:l + w]
        wp = world[i, t:t + h, l:l + w]
        rz = rays[i, t:t + h, l:l + w, 2]
        img = images[i, :, t:t + h, l:l + w].transpose(1, 2, 0)
        keep = np.isfinite(wp).all(-1) & (c >= np.percentile(c, conf_percentile))

        cam = views.cameras[i]                         # 已随图像缩放的相机
        sx, sy = W0 / w, H0 / h
        K0 = np.array([[cam.fx * sx, 0, cam.cx * sx], [0, cam.fy * sy, cam.cy * sy], [0, 0, 1.0]])
        w2c = np.linalg.inv(c2w[i])
        out_views.append(CameraView(
            image=str(p), width=W0, height=H0, intrinsics=K0, extrinsics=w2c[:3, :4],
            depth=d * rz, depth_confidence=c, camera_model=type(cam).__name__))
        pts.append(wp[keep])
        cols.append((np.clip(img[keep], 0, 1) * 255).astype(np.uint8))

    points = np.concatenate(pts).astype(np.float64)
    colors = np.concatenate(cols)
    if len(points) > max_points:
        idx = np.random.default_rng(0).choice(len(points), max_points, replace=False)
        points, colors = points[idx], colors[idx]
    return ReconstructionResult(method="any3r", views=out_views, points=points, colors=colors)


def run_any3r(set_name: str = "all", camera: str = "colmap", calib: str | Path | None = None,
              hfov_deg: float = 60.0, size: int = 512, device: str = "cuda", weights: str | Path | None = None,
              out_dir: Path | None = None, frames: int = 0, repeats: int = 3, tag: str | None = None) -> dict:
    """跑两个数据集并评估。计时：预处理（prepare）与 forward（infer）分开，各取 repeats 次最小值。"""
    import torch

    model = load_model(weights, device)
    calib = calib or (method_outputs_dir("colmap") / "colmap_cameras.json")
    sets = prepare_sets(set_name, frames)

    warm_paths = [str(p) for p in prepare_sets("images_lite")["images_lite"][:2]]     # 预热，不计时
    warm = prepare(warm_paths, build_cameras(camera, warm_paths, calib, hfov_deg), size, device)
    model.infer(warm.images, warm.rays)
    torch.cuda.synchronize()
    print("warmup done")

    tag = tag or {"colmap": "calib", "fov": "fov"}.get(camera, camera)
    out_dir = Path(out_dir) if out_dir else default_out_dir("any3r")
    summary = {}
    for name, paths in sets.items():
        paths = [str(p) for p in paths]
        cams = build_cameras(camera, paths, calib, hfov_deg)
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        pre_s, fwd_s, latest = [], [], None
        for _ in range(repeats):
            with Timer(device) as pre:
                views = prepare(paths, cams, size, device)
            with Timer(device) as fwd:
                pred = model.infer(views.images, views.rays)
            pre_s.append(pre.seconds)
            fwd_s.append(fwd.seconds)
            latest = (views, pred)
        peak_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.startswith("cuda") else float("nan")
        views, pred = latest
        print(f"  [{name}] {len(paths)} 张 画布 {tuple(views.images.shape[-2:])}  预处理 {min(pre_s):.2f}s  "
              f"forward {min(fwd_s):.2f}s（{', '.join(f'{x:.2f}' for x in fwd_s)}）  峰值显存 {peak_gb:.1f} GB")

        result = build_result(paths, views, pred, cams, Image.open(paths[0]).size)
        metrics = report_and_save(
            result, name, min(fwd_s), out_dir, tag=tag, render=not frames, metrics_name="any3r",
            intrinsics=np.stack([v.intrinsics for v in result.views]),
            extra={"preprocess_s": round(min(pre_s), 2), "forward_all_s": [round(x, 2) for x in fwd_s],
                   "peak_mem_gb": round(peak_gb, 2), "size": size, "canvas_hw": list(views.images.shape[-2:]),
                   "camera": camera, "hfov_deg": hfov_deg if camera == "fov" else None})
        summary[name] = {"camera": camera, "forward_s": min(fwd_s), "preprocess_s": min(pre_s), "peak_mem_gb": peak_gb,
                         **metrics}
    return summary


def add_parser(sub) -> None:
    p = sub.add_parser("any3r", help="Any3R 位姿 + 稠密点云（需 third_party/Any3R 与 4.58 GB 权重）")
    p.add_argument("--set", default="all", choices=["all", "images", "images_lite"])
    p.add_argument("--camera", default="colmap", choices=CAMERA_MODES,
                   help="colmap：用 COLMAP 标定；fov：只猜水平视场角（无标定）")
    p.add_argument("--calib", default=None, help="COLMAP 标定 json（默认 methods/colmap/outputs/colmap_cameras.json）")
    p.add_argument("--hfov", type=float, default=60.0, help="--camera fov 时的水平视场角（度）")
    p.add_argument("--size", type=int, default=512, help="输入长边（默认 512）")
    p.add_argument("--device", default="cuda")
    p.add_argument("--weights", default=None, help="权重目录（默认 weights/Any3R）")
    p.add_argument("--frames", type=int, default=0, help="仅跑前 N 帧做冒烟")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--tag", default=None, help="输出后缀（默认 calib / fov）")
    p.add_argument("--out", default=None)
    p.set_defaults(func=lambda a: run_any3r(a.set, a.camera, a.calib, a.hfov, a.size, a.device, a.weights,
                                            a.out, a.frames, a.repeats, a.tag))


def run(**kwargs) -> dict:
    """注册表统一入口：等同 :func:`run_any3r`。"""
    return run_any3r(**kwargs)
