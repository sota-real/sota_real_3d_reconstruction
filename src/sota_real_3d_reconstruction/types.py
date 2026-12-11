"""所有重建方案共用的结果对象。

两种位姿方案（以及各基线）都填充同一个 :class:`ReconstructionResult`：
每张图的位姿 + 整体点云；方法特有的附加字段按需填充（见字段注释）。

约定：
    - 外参为「世界 -> 相机」的 [R|t]（3×4），OpenCV 坐标系（x 右、y 下、z 向前）。
    - 内参对应「原图」像素坐标。
    - 所有方法只恢复到相似变换：输出已统一到第一张图相机坐标系，但**尺度未知**。
"""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict

Method = Literal["vggt", "colmap", "abot", "zipmap", "gluemap", "da3", "any3r"]


class CameraView(BaseModel):
    """单张图像的结果。

    公共字段（所有方法都会填充）:
        image / width / height : 原图路径与像素尺寸
        intrinsics             : (3,3) 内参，原图像素坐标
        extrinsics             : (3,4) 世界->相机 [R|t]（OpenCV 约定）

    仅 VGGT-Omega / DA3 / Any3R 填充:
        depth                  : (h,w) 沿光轴的 z 深度，分辨率是模型预处理后的尺寸
        depth_confidence       : (h,w) 深度置信度

    仅 COLMAP / Any3R（标定输入） 填充:
        camera_model           : 相机模型名（COLMAP 命名或 Any3R 的类名）
        distortion             : 畸变系数（不含 fx, fy, cx, cy）
        num_observations       : 该图参与观测的稀疏 3D 点数量（仅 COLMAP）
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    image: str
    width: int
    height: int
    intrinsics: np.ndarray
    extrinsics: np.ndarray

    depth: np.ndarray | None = None
    depth_confidence: np.ndarray | None = None
    camera_model: str | None = None
    distortion: np.ndarray | None = None
    num_observations: int | None = None

    @property
    def name(self) -> str:
        """图像文件名，用作跨方法匹配的键。"""
        from pathlib import Path

        return Path(self.image).name


class ReconstructionResult(BaseModel):
    """统一的场景重建结果。

    公共字段:
        method        : 方案名
        views         : 每张已注册图像的 CameraView（位姿 + 内参）
        points        : (N,3) 世界坐标点云
        colors        : (N,3) uint8 RGB
        skipped_images: 方法未能给出位姿的图像

    仅 VGGT-Omega / DA3:
        稠密深度在 views[i].depth / views[i].depth_confidence

    仅 COLMAP / GLUEMAP（稀疏三角化）:
        point_track_length        : (N,) 每个 3D 点被多少张图观测到
        point_reprojection_error  : (N,) 每个点的平均重投影误差（像素）
        mean_reprojection_error   : 场景平均重投影误差（像素）
        mean_track_length         : 场景平均 track 长度
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    method: Method
    views: list[CameraView]
    points: np.ndarray
    colors: np.ndarray
    skipped_images: list[str] = []

    point_track_length: np.ndarray | None = None
    point_reprojection_error: np.ndarray | None = None
    mean_reprojection_error: float | None = None
    mean_track_length: float | None = None

    def summary(self) -> str:
        """打印字段归属，便于确认哪些输出是各方法共有的、哪些是独有的。"""
        lines = [
            f"方法: {self.method}",
            f"  相机/位姿: {len(self.views)} 张"
            + (f"（跳过 {len(self.skipped_images)} 张）" if self.skipped_images else ""),
            f"  点云: {len(self.points):,} 点",
            "  公共输出 : views[i].{image,width,height,intrinsics,extrinsics}, points, colors",
        ]
        if self.views and self.views[0].depth is not None:
            lines.append("  独有    : views[i].{depth,depth_confidence}（稠密，预处理分辨率）")
        elif self.mean_reprojection_error is not None:
            lines.append(
                "  独有    : point_track_length, point_reprojection_error, "
                f"mean_reprojection_error={self.mean_reprojection_error:.3f}px, "
                f"mean_track_length={self.mean_track_length:.2f}"
            )
        return "\n".join(lines)


def camera_centers(result: ReconstructionResult) -> np.ndarray:
    """每张图的光心在世界坐标系中的位置：C = -Rᵀt，形状 (S,3)。"""
    return np.stack([-v.extrinsics[:3, :3].T @ v.extrinsics[:, 3] for v in result.views])


def centers_from_extrinsics(extrinsics: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
    """由一组 (S,3,4) 外参求光心。"""
    ext = np.asarray(extrinsics, dtype=np.float64)
    return np.stack([-e[:3, :3].T @ e[:, 3] for e in ext])


def view_by_name(result: ReconstructionResult, name: str) -> CameraView:
    from pathlib import Path

    for view in result.views:
        if Path(view.image).name == name:
            return view
    raise KeyError(f"结果里没有图像 {name}")
