"""COLMAP 增量式 SfM：SIFT + exhaustive matching + mapper。

说明：
    - pip 版 ``pycolmap`` 不含 CUDA，只能做**稀疏**重建（特征三角化点）；
      稠密 MVS（``patch_match_stereo``）只有 CUDA 实现，需 apt/源码编译的 CUDA 版 colmap。
    - 本基准把 14 张 COLMAP 重建当作伪参考（无真值时的相对基准），见 docs/report.md §1.2。
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np

from sota_real_3d_reconstruction.geometry import canonicalize
from sota_real_3d_reconstruction.registry import load_adapter
from sota_real_3d_reconstruction.types import CameraView, ReconstructionResult

METHOD = "colmap"
DISPLAY_NAME = "COLMAP"
# 样例场景接近平面（俯拍树冠），必须放宽平面场景限制
COLMAP_MAX_H_INLIER_RATIO = 0.95
COLMAP_INIT_MIN_TRI_ANGLE = 4.0
CONFIG = {"max_h_inlier_ratio": COLMAP_MAX_H_INLIER_RATIO, "init_min_tri_angle": COLMAP_INIT_MIN_TRI_ANGLE}

# fx, fy 分开的模型，前 4 个参数是 fx, fy, cx, cy；其余模型前 3 个是 f, cx, cy
_FX_FY_MODELS = ("PINHOLE", "OPENCV", "FULL_OPENCV", "OPENCV_FISHEYE")


def colmap_distortion(model_name: str, params) -> np.ndarray:
    """从 COLMAP 相机参数里取出畸变系数（去掉焦距与主点）。"""
    n = 4 if str(model_name).upper() in _FX_FY_MODELS else 3
    return np.asarray(params, dtype=np.float64)[n:]


def reconstruct_with_colmap(
    image_paths: Sequence[str | os.PathLike],
    workspace: str | os.PathLike | None = None,
) -> ReconstructionResult:
    """用 COLMAP 增量式 SfM 重建。

    返回：未注册的图像会放进 skipped_images；点云是稀疏三角化点。尺度与 VGGT-Omega 一样是任意的。
    ``workspace`` 给定时保留中间文件（database.db / images / sparse），便于后续稠密 MVS。
    """
    try:
        import pycolmap
    except ImportError as exc:  # pragma: no cover
        raise ImportError("需要 pycolmap：uv sync --extra colmap") from exc

    paths = load_adapter("vggt_omega")._validate_images(image_paths)
    temp_dir = None
    if workspace is None:
        temp_dir = tempfile.TemporaryDirectory(prefix="colmap_scene_")
        root = Path(temp_dir.name)
    else:
        root = Path(workspace)
        root.mkdir(parents=True, exist_ok=True)
    image_dir = root / "images"
    image_dir.mkdir(exist_ok=True)
    sparse_dir = root / "sparse"
    sparse_dir.mkdir(exist_ok=True)
    database = root / "database.db"

    # COLMAP 要求图像位于同一目录且文件名唯一，用符号链接保持原始路径不变
    name_to_path: dict[str, str] = {}
    for index, path in enumerate(paths):
        name = f"{index:03d}{Path(path).suffix.lower() or '.jpg'}"
        link = image_dir / name
        if link.exists() or link.is_symlink():
            link.unlink()
        os.symlink(Path(path).resolve(), link)
        name_to_path[name] = path

    pycolmap.extract_features(str(database), str(image_dir), image_names=sorted(name_to_path))
    verification = pycolmap.TwoViewGeometryOptions()
    verification.max_H_inlier_ratio = COLMAP_MAX_H_INLIER_RATIO
    pycolmap.match_exhaustive(str(database), verification_options=verification)
    options = pycolmap.IncrementalPipelineOptions()
    options.mapper.init_min_tri_angle = COLMAP_INIT_MIN_TRI_ANGLE
    reconstructions = pycolmap.incremental_mapping(
        str(database), str(image_dir), str(sparse_dir), options=options
    )

    if not reconstructions:
        if temp_dir is not None:
            temp_dir.cleanup()
        raise RuntimeError("COLMAP 未能重建任何模型（图像重叠不足或纹理太弱）")

    reconstruction = max(reconstructions.values(), key=lambda rec: (len(rec.images), len(rec.points3D)))
    order = {name: index for index, name in enumerate(sorted(name_to_path))}

    # 每张图被多少稀疏点观测到
    observation_counts: dict[int, int] = {}
    for point in reconstruction.points3D.values():
        for element in point.track.elements:
            observation_counts[element.image_id] = observation_counts.get(element.image_id, 0) + 1

    registered: list[tuple[int, CameraView]] = []
    for image in reconstruction.images.values():
        camera = reconstruction.cameras[image.camera_id]
        pose = np.asarray(image.cam_from_world().matrix(), dtype=np.float64)
        view = CameraView(
            image=name_to_path[image.name],
            width=int(camera.width),
            height=int(camera.height),
            intrinsics=np.asarray(camera.calibration_matrix(), dtype=np.float64),
            extrinsics=pose,
            camera_model=camera.model.name,
            distortion=colmap_distortion(camera.model.name, camera.params),
            num_observations=observation_counts.get(image.image_id, 0),
        )
        registered.append((order[image.name], view))
    registered.sort(key=lambda item: item[0])
    views = [view for _, view in registered]
    registered_names = {image.name for image in reconstruction.images.values()}
    skipped = [path for name, path in name_to_path.items() if name not in registered_names]

    points = np.asarray([point.xyz for point in reconstruction.points3D.values()], dtype=np.float32)
    colors = np.asarray([point.color for point in reconstruction.points3D.values()], dtype=np.uint8)
    track_length = np.asarray([len(point.track.elements) for point in reconstruction.points3D.values()], dtype=np.int32)
    errors = np.asarray([point.error for point in reconstruction.points3D.values()], dtype=np.float32)

    extrinsics_all = np.stack([view.extrinsics for view in views])
    extrinsics_all, points = canonicalize(extrinsics_all, points)
    for view, pose in zip(views, extrinsics_all):
        view.extrinsics = pose

    result = ReconstructionResult(
        method="colmap",
        views=views,
        points=points,
        colors=colors,
        skipped_images=skipped,
        point_track_length=track_length,
        point_reprojection_error=errors,
        mean_reprojection_error=float(reconstruction.compute_mean_reprojection_error()),
        mean_track_length=float(reconstruction.compute_mean_track_length()),
    )
    if temp_dir is not None:
        temp_dir.cleanup()
    return result


def run(
    image_paths: Sequence[str | os.PathLike],
    workspace: str | os.PathLike | None = None,
) -> ReconstructionResult:
    """注册表统一入口：等同 :func:`reconstruct_with_colmap`。"""
    return reconstruct_with_colmap(image_paths, workspace=workspace)
