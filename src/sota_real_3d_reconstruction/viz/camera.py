"""投影与虚拟相机。约定与 :mod:`sota_real_3d_reconstruction.types` 一致：外参 [R|t] 为世界->相机，OpenCV 坐标系。"""

from __future__ import annotations

import numpy as np

from sota_real_3d_reconstruction.types import CameraView


def project(P: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """世界点 -> 像素坐标 ``u, v`` 与相机系深度 ``z``。"""
    pc = P @ R.T + t
    z = pc[:, 2]
    u = K[0, 0] * pc[:, 0] / z + K[0, 2]
    v = K[1, 1] * pc[:, 1] / z + K[1, 2]
    return u, v, z


def crop_mask(P: np.ndarray, view: CameraView, crop: tuple[int, int, int, int]) -> np.ndarray:
    """落在原图裁剪区域 (x0,y0,x1,y1) 内且在相机前方的点掩码。"""
    u, v, z = project(P, view.extrinsics[:3, :3], view.extrinsics[:3, 3], view.intrinsics)
    x0, y0, x1, y1 = crop
    return (u >= x0) & (u < x1) & (v >= y0) & (v < y1) & (z > 0)


def crop_camera(view: CameraView, crop: tuple[int, int, int, int], scale: float):
    """原图裁剪区域 (x0,y0,x1,y1) 的虚拟内参：在 scale 倍分辨率下渲染该区域。

    返回 ``(R, t, K, W, H)``。
    """
    x0, y0, x1, y1 = crop
    K = view.intrinsics.astype(np.float64).copy()
    K[0, 0] *= scale
    K[1, 1] *= scale
    K[0, 2] = (K[0, 2] - x0) * scale
    K[1, 2] = (K[1, 2] - y0) * scale
    W, H = int(round((x1 - x0) * scale)), int(round((y1 - y0) * scale))
    return view.extrinsics[:3, :3], view.extrinsics[:3, 3], K, W, H


def rotate(v: np.ndarray, axis: np.ndarray, deg: float) -> np.ndarray:
    """Rodrigues 公式：把向量 v 绕单位轴 axis 旋转 deg 度。"""
    a = np.deg2rad(deg)
    return v * np.cos(a) + np.cross(axis, v) * np.sin(a) + axis * (axis @ v) * (1 - np.cos(a))


def look_at(C: np.ndarray, target: np.ndarray, up: np.ndarray):
    """构造 OpenCV 约定（z 向前）的外参：相机在 C，看向 target。返回 ``(R, t)``。"""
    f = target - C
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    y = np.cross(f, x)
    R = np.stack([x, y, f])
    return R, -R @ C


def camera_matrix(fov_deg: float, W: int, H: int) -> np.ndarray:
    f = W / (2 * np.tan(np.deg2rad(fov_deg) / 2))
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])


def oblique_camera(view: CameraView, P_in: np.ndarray, up_angle: float = 28.0, fov: float = 50.0,
                   W: int = 1000, H: int = 1100, dist: float = 2.0):
    """绕「上」轴旋转视线得到斜视虚拟相机，看向 ROI 包围盒中心。返回 ``(R, t, K, W, H)``。"""
    R = view.extrinsics[:3, :3]
    up = -R[1]
    fwd = R[2]
    target = (P_in.min(0) + P_in.max(0)) / 2
    extent = float((P_in.max(0) - P_in.min(0)).max())
    f_new = rotate(fwd, up, up_angle)
    C = target - dist * extent * f_new + 0.25 * extent * up
    Rv, tv = look_at(C, target, up)
    return Rv, tv, camera_matrix(fov, W, H), W, H


def view_from_frame(frame_R: np.ndarray, target: np.ndarray, extent: float, up_offset: float,
                    yaw_deg: float = 30.0, dist_factor: float = 1.25, fov: float = 50.0,
                    W: int = 1100, H: int = 900):
    """以参考第一帧为基准、绕 up 轴转 yaw_deg 的统一虚拟相机（跨方案对比用）。"""
    up = -frame_R[1]
    fwd = rotate(frame_R[2], up, yaw_deg)
    C = target - dist_factor * extent * fwd + up_offset * extent * up
    R, t = look_at(C, target, up)
    return R, t, camera_matrix(fov, W, H), W, H
