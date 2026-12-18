"""VGGT-Omega 前馈重建：一次 forward 得到每张图的位姿 + 稠密深度，再反投影成点云。

论文：VGGT-Ω, arXiv 2605.15195（paper/VGGT-Omega_2605.15195.pdf）
权重：``vggt_omega_1b_512.pt``（1B 参数，512 输入），见 scripts/download_weights.sh
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np

from sota_real_3d_reconstruction.geometry import canonicalize
from sota_real_3d_reconstruction.paths import VGGT_CHECKPOINT
from sota_real_3d_reconstruction.types import CameraView, ReconstructionResult

METHOD = "vggt_omega"
DISPLAY_NAME = "VGGT-Omega"
# 稠密点云预算：超过则按步长降采样（14 张 512 输入约 32 万点）
VGGT_DENSE_POINT_BUDGET = 600_000
CONFIG = {"image_resolution": 512, "mode": "balanced", "dense_point_budget": VGGT_DENSE_POINT_BUDGET}


def _validate_images(image_paths: Sequence[str | os.PathLike]) -> list[str]:
    paths = [str(Path(p)) for p in image_paths]
    if len(paths) < 2:
        raise ValueError("至少需要 2 张图像")
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"找不到图像: {missing}")
    return paths


def _image_size(path: str) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def load_vggt_model(checkpoint: str | os.PathLike = VGGT_CHECKPOINT, device: str = "auto"):
    """加载模型（不计时）。返回 ``(model, torch.device)``。"""
    import torch
    from vggt_omega.models import VGGTOmega

    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"找不到权重: {checkpoint}（先运行 scripts/download_weights.sh vggt）")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_device = torch.device(device)
    model = VGGTOmega().to(torch_device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model, torch_device


def preprocess_images(image_paths: Sequence[str], image_resolution: int = 512, mode: str = "balanced"):
    """上游预处理：裁剪到支持的长宽比 + 缩放，返回 (1,S,3,H,W) float tensor（CPU）。"""
    from vggt_omega.utils.load_fn import load_and_preprocess_images

    return load_and_preprocess_images(list(image_paths), mode=mode, image_resolution=image_resolution)


def reconstruct_from_predictions(
    paths: list[str],
    predictions: dict,
    dense_budget: int = VGGT_DENSE_POINT_BUDGET,
    image_resolution: int = 512,
    mode: str = "balanced",
) -> ReconstructionResult:
    """把一次 forward 的输出组装成统一的 :class:`ReconstructionResult`。

    predictions 需含 ``images`` (1,S,3,H,W)、``pose_enc``、``depth`` (1,S,H,W,1)、``depth_conf`` (1,S,H,W)。
    ``image_resolution`` / ``mode`` 必须与 :func:`preprocess_images` 一致，内参才能还原到原图像素坐标。
    """
    from vggt_omega.utils.pose_enc import encoding_to_camera

    height, width = predictions["images"].shape[-2:]
    extrinsics_all, intrinsics_all = encoding_to_camera(predictions["pose_enc"], (height, width))
    extrinsics_all = extrinsics_all[0].float().cpu().numpy()      # (S,3,4)
    intrinsics_all = intrinsics_all[0].float().cpu().numpy()      # (S,3,3)
    depth_all = predictions["depth"][0, :, :, :, 0].float().cpu().numpy()      # (S,H,W)
    conf_all = predictions["depth_conf"][0].float().cpu().numpy()              # (S,H,W)
    rgb_all = (predictions["images"][0].permute(0, 2, 3, 1).float().cpu().numpy() * 255).astype(np.uint8)

    # 模型内参是预处理后图像的；还原到原图像素坐标
    from PIL import Image
    from vggt_omega.utils.load_fn import (
        _balanced_target_shape,
        _crop_to_supported_aspect_ratio,
        _max_size_target_shape,
    )

    views: list[CameraView] = []
    for i, path in enumerate(paths):
        orig_w, orig_h = _image_size(path)
        with Image.open(path) as image:
            cropped_w, cropped_h = _crop_to_supported_aspect_ratio(image.convert("RGB")).size
        left = max((orig_w - cropped_w) // 2, 0)
        top = max((orig_h - cropped_h) // 2, 0)
        scale_x = width / cropped_w
        scale_y = height / cropped_h
        aspect = cropped_h / cropped_w
        if mode == "balanced":
            target_h, target_w = _balanced_target_shape(aspect, image_resolution, 16)
        else:
            target_h, target_w = _max_size_target_shape(aspect, image_resolution, 16)
        pad_left = max((width - target_w) // 2, 0)
        pad_top = max((height - target_h) // 2, 0)

        K = intrinsics_all[i].copy()
        K[0, 0] /= scale_x
        K[1, 1] /= scale_y
        K[0, 2] = (intrinsics_all[i][0, 2] - pad_left) / scale_x + left
        K[1, 2] = (intrinsics_all[i][1, 2] - pad_top) / scale_y + top

        views.append(
            CameraView(
                image=path,
                width=orig_w,
                height=orig_h,
                intrinsics=K,
                extrinsics=extrinsics_all[i].copy(),
                depth=depth_all[i],
                depth_confidence=conf_all[i],
            )
        )

    # 稠密点云：逐像素射线 x 深度，过滤低置信度，并按总预算降采样
    frame_count, h, w = depth_all.shape
    stride = max(1, int(np.ceil(np.sqrt(frame_count * h * w / dense_budget))))
    grid_v, grid_u = np.meshgrid(np.arange(0, h, stride), np.arange(0, w, stride), indexing="ij")
    points_list, colors_list = [], []
    for i in range(frame_count):
        fx, fy = intrinsics_all[i][0, 0], intrinsics_all[i][1, 1]
        cx, cy = intrinsics_all[i][0, 2], intrinsics_all[i][1, 2]
        depth = depth_all[i][::stride, ::stride]
        conf = conf_all[i][::stride, ::stride]
        keep = conf >= np.percentile(conf, 20)
        cam_points = np.stack(
            [(grid_u - cx) / fx * depth, (grid_v - cy) / fy * depth, depth], axis=-1)
        rotation, translation = extrinsics_all[i][:3, :3], extrinsics_all[i][:, 3]
        world_points = (cam_points - translation) @ rotation           # R^T (p - t)
        points_list.append(world_points[keep])
        colors_list.append(rgb_all[i][::stride, ::stride][keep])

    points = np.concatenate(points_list, axis=0).astype(np.float32)
    colors = np.concatenate(colors_list, axis=0).astype(np.uint8)

    extrinsics_all, points = canonicalize(extrinsics_all, points)
    for view, pose in zip(views, extrinsics_all):
        view.extrinsics = pose

    return ReconstructionResult(method="vggt", views=views, points=points, colors=colors)


def reconstruct_with_vggt(
    image_paths: Sequence[str | os.PathLike],
    checkpoint: str | os.PathLike = VGGT_CHECKPOINT,
    image_resolution: int = 512,
    device: str = "auto",
    mode: str = "balanced",
) -> ReconstructionResult:
    """用 ``vggt_omega_1b_512.pt`` 对图像数组做一次前馈重建。

    返回：每张图的位姿 + 稠密深度（两者共享同一世界系），以及由深度反投影得到的稠密点云。
    """
    import torch

    paths = _validate_images(image_paths)
    model, torch_device = load_vggt_model(checkpoint, device)
    images = preprocess_images(paths, image_resolution, mode).to(torch_device)
    with torch.inference_mode():
        predictions = model(images)
    return reconstruct_from_predictions(paths, predictions, image_resolution=image_resolution, mode=mode)


def run(
    image_paths: Sequence[str | os.PathLike],
    checkpoint: str | os.PathLike = VGGT_CHECKPOINT,
    image_resolution: int = 512,
    device: str = "auto",
    mode: str = "balanced",
) -> ReconstructionResult:
    """注册表统一入口：等同 :func:`reconstruct_with_vggt`。"""
    return reconstruct_with_vggt(
        image_paths, checkpoint=checkpoint, image_resolution=image_resolution, device=device, mode=mode)
