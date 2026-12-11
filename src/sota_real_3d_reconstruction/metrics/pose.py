"""位姿 / 点云一致性指标。

没有真值时，以参考重建（本基准用 14 张 COLMAP）为伪参考：
    1. 用相机中心做 Umeyama 相似变换对齐（消除坐标系与尺度差异）；
    2. 计算相机中心 RMSE（% 参考轨迹跨度）、旋转夹角均值；
    3. 相邻帧相对位姿误差 RPE（对全局相似变换完全不变，是最「硬」的指标）；
    4. 点云一致性：参考稀疏点到对齐后点云的最近距离。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from sota_real_3d_reconstruction.geometry import angle_deg, apply_similarity, trajectory_span, umeyama
from sota_real_3d_reconstruction.types import ReconstructionResult, camera_centers


def reference_index(ref: ReconstructionResult) -> dict[str, int]:
    """参考重建的 文件名 -> 下标 映射，用于按图像名对齐两个结果的公共视图。"""
    return {view.name: i for i, view in enumerate(ref.views)}


def pose_metrics(result: ReconstructionResult, ref: ReconstructionResult, ref_index: dict[str, int]) -> dict:
    """result 与参考重建在公共图像上的位姿一致性。

    返回 dict（角度单位为度，距离为 % 轨迹跨度），其中 ``_align`` 为对齐用的 ``(s, R, t)``，
    可继续传给 :func:`cloud_metrics`。
    """
    idx = [ref_index[v.name] for v in result.views]
    cv, cc = camera_centers(result), camera_centers(ref)
    s, rot, t = umeyama(cv, cc[idx])
    aligned = apply_similarity(cv, s, rot, t)
    span = trajectory_span(cc[idx])
    cerr = np.linalg.norm(aligned - cc[idx], axis=1) / span * 100
    rerr = [angle_deg(ref.views[j].extrinsics[:3, :3], result.views[i].extrinsics[:3, :3] @ rot.T)
            for i, j in enumerate(idx)]
    # 相邻帧相对位姿误差（对全局相似变换完全不变；基线方向要先转到对齐后的坐标系再比较）
    rpe_rot, rpe_dir = [], []
    for a in range(len(result.views) - 1):
        b = a + 1
        r_rel_m = result.views[a].extrinsics[:3, :3] @ result.views[b].extrinsics[:3, :3].T
        r_rel_r = ref.views[idx[a]].extrinsics[:3, :3] @ ref.views[idx[b]].extrinsics[:3, :3].T
        rpe_rot.append(angle_deg(r_rel_m, r_rel_r))
        d_m, d_r = rot @ (cv[b] - cv[a]), cc[idx[b]] - cc[idx[a]]
        cos = np.dot(d_m, d_r) / (np.linalg.norm(d_m) * np.linalg.norm(d_r) + 1e-12)
        rpe_dir.append(float(np.degrees(np.arccos(np.clip(cos, -1, 1)))))
    return {
        "common_views": len(idx),
        "scale": float(s),
        "center_rmse_pct": float(np.sqrt((cerr ** 2).mean())),
        "center_max_pct": float(cerr.max()),
        "center_per_view_pct": cerr.tolist(),
        "rotation_mean_deg": float(np.mean(rerr)),
        "rotation_max_deg": float(np.max(rerr)),
        "rpe_rot_mean_deg": float(np.mean(rpe_rot)),
        "rpe_rot_max_deg": float(np.max(rpe_rot)),
        "rpe_dir_mean_deg": float(np.mean(rpe_dir)),
        "rpe_dir_max_deg": float(np.max(rpe_dir)),
        "_align": (s, rot, t),
    }


def cloud_metrics(result: ReconstructionResult, ref: ReconstructionResult, align) -> dict:
    """参考稀疏点 -> 对齐后 result 点云 的最近距离（% 参考点云跨度）。``align`` 取自 pose_metrics["_align"]。"""
    s, rot, t = align
    p = apply_similarity(result.points, s, rot, t)
    span = trajectory_span(ref.points)
    d_ref, _ = cKDTree(p).query(ref.points, k=1, workers=-1)
    return {
        "ref_to_result_median_pct": float(np.median(d_ref) / span * 100),
        "ref_to_result_p90_pct": float(np.percentile(d_ref, 90) / span * 100),
        "ref_inlier_1pct": float((d_ref < 0.01 * span).mean() * 100),
        "ref_inlier_2pct": float((d_ref < 0.02 * span).mean() * 100),
    }


def evaluate_result(result: ReconstructionResult, ref: ReconstructionResult) -> dict:
    """位姿 + 点云一次算完；``_align`` 不写入结果。"""
    pm = pose_metrics(result, ref, reference_index(ref))
    cm = cloud_metrics(result, ref, pm.pop("_align"))
    return {"pose": pm, "cloud": cm, "points": int(len(result.points))}


def format_pose_line(pm: dict) -> str:
    return (f"中心 RMSE {pm['center_rmse_pct']:.2f}% | 旋转均值 {pm['rotation_mean_deg']:.2f}° "
            f"最大 {pm['rotation_max_deg']:.2f}° | 相邻 RPE 旋转 {pm['rpe_rot_mean_deg']:.2f}° "
            f"方向 {pm['rpe_dir_mean_deg']:.2f}°")


def set_name_of(result: ReconstructionResult) -> str:
    """从图像路径推断数据集名（data/images 或 data/images_lite）。"""
    parent = Path(result.views[0].image).resolve().parent.name if result.views else ""
    return parent
