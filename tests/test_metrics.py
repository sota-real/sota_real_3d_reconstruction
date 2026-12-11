"""统一指标测试：合成相似变换（应得 0 误差）+ 真实缓存回归（跳过若无缓存）。"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from sota_real_3d_reconstruction.geometry import apply_similarity
from sota_real_3d_reconstruction.metrics.pose import cloud_metrics, evaluate_result, pose_metrics, reference_index
from sota_real_3d_reconstruction.types import CameraView, ReconstructionResult, camera_centers


def _skip_if_no_cache() -> None:
    if not Path("outputs/cache/recon_cache.pkl").is_file():
        raise unittest.SkipTest("无重建缓存")


def _rotation_z(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def _synthetic_result(n_views: int = 6, seed: int = 0) -> ReconstructionResult:
    """n_views 个相机沿 x 轴排列、都看向 +z；点云为随机平面点。"""
    rng = np.random.default_rng(seed)
    views = []
    for i in range(n_views):
        R = _rotation_z(5 * i)
        C = np.array([0.2 * i, 0.1 * np.sin(i), 0.0])
        views.append(CameraView(image=f"{i:03d}.JPG", width=640, height=480,
                                intrinsics=np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1.0]]),
                                extrinsics=np.hstack([R, (-R @ C)[:, None]])))
    points = rng.normal(size=(500, 3)) * [2, 1, 0.05] + np.array([0.5, 0, 5.0])
    colors = np.full((500, 3), 128, np.uint8)
    return ReconstructionResult(method="colmap", views=views, points=points, colors=colors)


def _similarity_transformed(result: ReconstructionResult, s: float, R: np.ndarray, t: np.ndarray) -> ReconstructionResult:
    """把世界做相似变换 p' = s·R·p + t：相机中心同样变换，朝向变为 R_c·Rᵀ。"""
    views = []
    for v in result.views:
        R_c, C = v.extrinsics[:3, :3], -v.extrinsics[:3, :3].T @ v.extrinsics[:, 3]
        R_new = R_c @ R.T
        C_new = s * R @ C + t
        views.append(CameraView(image=v.image, width=v.width, height=v.height, intrinsics=v.intrinsics,
                                extrinsics=np.hstack([R_new, (-R_new @ C_new)[:, None]])))
    return ReconstructionResult(method="vggt", views=views, points=apply_similarity(result.points, s, R, t),
                                colors=result.colors)


def test_pose_metrics_zero_after_similarity():
    ref = _synthetic_result()
    moved = _similarity_transformed(ref, s=3.7, R=_rotation_z(33.0), t=np.array([10, -4, 2]))
    pm = pose_metrics(moved, ref, reference_index(ref))
    # arccos 在 1 附近的数值精度约 1e-6 量级，这里只要求「实质为 0」
    assert pm["center_rmse_pct"] < 1e-6 and pm["rotation_mean_deg"] < 1e-3
    assert pm["rpe_rot_mean_deg"] < 1e-3 and pm["rpe_dir_mean_deg"] < 1e-3
    assert abs(pm["scale"] - 1 / 3.7) < 1e-6                    # 把 moved 缩回参考：1/s
    cm = cloud_metrics(moved, ref, pm["_align"])
    assert cm["ref_to_result_median_pct"] < 1e-6 and cm["ref_inlier_1pct"] == 100.0


def test_pose_metrics_detects_drift():
    ref = _synthetic_result()
    drifted = _similarity_transformed(ref, 1.0, np.eye(3), np.zeros(3))
    views = drifted.views
    for v in views[3:]:                                          # 后半段相机整体抬高（漂移）
        C = -v.extrinsics[:3, :3].T @ v.extrinsics[:, 3] + np.array([0, 0.3, 0])
        v.extrinsics = np.hstack([v.extrinsics[:3, :3], (-v.extrinsics[:3, :3] @ C)[:, None]])
    drifted = ReconstructionResult(method="vggt", views=views, points=drifted.points, colors=drifted.colors)
    pm = pose_metrics(drifted, ref, reference_index(ref))
    assert pm["center_rmse_pct"] > 1.0 and pm["rpe_dir_mean_deg"] > 1.0
    metrics = evaluate_result(drifted, ref)
    assert "_align" not in metrics["pose"] and metrics["points"] == len(drifted.points)


def test_pose_metrics_on_real_cache():
    """回归：VGGT-Omega vs 14 张 COLMAP 参考，应复现报告 §2.1 的量级。"""
    _skip_if_no_cache()
    from sota_real_3d_reconstruction.io import load_cache

    cache = load_cache("outputs/cache/recon_cache.pkl")
    ref = cache["images"]["colmap"]
    vggt = cache["images"]["vggt"]
    pm = pose_metrics(vggt, ref, reference_index(ref))
    assert pm["common_views"] == 14 and pm["center_rmse_pct"] < 1.0 and pm["rpe_rot_mean_deg"] < 1.0
    lite = cache["images_lite"]["vggt"]
    assert len(camera_centers(lite)) == 7


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except unittest.SkipTest:
                print(f"SKIP {name}")
