"""相似变换与坐标对齐工具（所有跨方法比较的基础）。

各方法只恢复到相似变换（旋转 + 平移 + 尺度），因此比较前必须先做 Umeyama 对齐。
"""

from __future__ import annotations

import numpy as np


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """求把 ``src`` 映射到 ``dst`` 的最小二乘相似变换 ``dst ≈ s·R·src + t``。

    返回 ``(scale, rotation 3x3, translation 3)``。
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    cov = dc.T @ sc / len(src)
    u, d, vt = np.linalg.svd(cov)
    sm = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:          # 反射 -> 旋转
        sm[-1, -1] = -1
    rot = u @ sm @ vt
    var_s = (sc ** 2).sum() / len(src)
    scale = float(np.trace(np.diag(d) @ sm) / var_s)
    return scale, rot, mu_d - scale * rot @ mu_s


def apply_similarity(points: np.ndarray, scale: float, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """对 (N,3) 点应用 ``s·R·p + t``。"""
    return (scale * (np.asarray(points) @ rotation.T)) + translation


def angle_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    """两个旋转矩阵之间的夹角（度）。"""
    c = (np.trace(r_a @ r_b.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def as_homogeneous(pose: np.ndarray) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :4] = pose
    return matrix


def invert_se3(pose: np.ndarray) -> np.ndarray:
    """求 3x4 [R|t] 的逆（返回 4x4）。"""
    return np.linalg.inv(as_homogeneous(pose))


def canonicalize(extrinsics: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """把世界坐标系变换到第一张图的相机坐标系（第一张图位姿变成 [I|0]）。

    extrinsics: (S,3,4)；返回新的 (S,3,4) 与变换后的点云。
    """
    to_first = invert_se3(extrinsics[0])                  # 旧世界 -> 第一相机
    new_views = np.stack([(as_homogeneous(pose) @ to_first)[:3, :] for pose in extrinsics])
    rotation, translation = extrinsics[0][:3, :3], extrinsics[0][:3, 3]
    new_points = points @ rotation.T + translation         # 世界 -> 第一相机
    return new_views, new_points


def canonicalize_result(result) -> None:
    """就地把 :class:`ReconstructionResult` 变换到第一张图的相机坐标系。"""
    extrinsics = np.stack([v.extrinsics for v in result.views])
    extrinsics, result.points = canonicalize(extrinsics, result.points)
    for view, pose in zip(result.views, extrinsics):
        view.extrinsics = pose


def bbox_diag(points: np.ndarray) -> float:
    """点云包围盒对角线长度，作为各种「相对场景尺度」参数的分母。"""
    points = np.asarray(points)
    if len(points) == 0:
        return 1.0
    size = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    return size if size > 1e-6 else 1.0


def trajectory_span(centers: np.ndarray) -> float:
    """相机轨迹跨度：光心包围盒对角线。"""
    return bbox_diag(np.asarray(centers))
