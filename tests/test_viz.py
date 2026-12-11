"""光栅化 / 相机工具冒烟测试（纯 numpy + PIL）。"""

from __future__ import annotations

import numpy as np
from PIL import Image

from sota_real_3d_reconstruction.types import CameraView
from sota_real_3d_reconstruction.viz.camera import crop_camera, crop_mask, look_at, project
from sota_real_3d_reconstruction.viz.compose import color_by_height, turbo
from sota_real_3d_reconstruction.viz.raster import render_points


def _front_camera(W: int = 64, H: int = 48) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    K = np.array([[50, 0, W / 2], [0, 50, H / 2], [0, 0, 1.0]])
    R = np.eye(3)
    C = np.array([0, 0, -5.0])
    _, t = look_at(C, np.zeros(3), np.array([0, -1.0, 0]))  # 看向 +z（OpenCV），up=-y
    return R, t, K


def test_render_points_shape_and_coverage():
    R, t, K = _front_camera()
    rng = np.random.default_rng(0)
    P = rng.uniform(-1, 1, size=(2_000, 3)) + np.array([0, 0, 0.0])
    P[:, 2] = rng.uniform(-1, 1, 2_000)                        # z ∈ [-1,1]，部分在相机前
    img = render_points(P, np.zeros((len(P), 3), np.uint8), R, t, K, 64, 48, radius=1, ss=1, bg=1.0)
    assert img.shape == (48, 64, 3) and img.min() >= 0 and img.max() <= 1
    assert (img == 0).any()                                      # 黑色点元画上了
    assert (img == 1.0).any()                                    # 白色背景保留


def test_project_and_crop_mask_roundtrip():
    R, t, K = _front_camera()
    P = np.array([[0, 0, 0.0], [0.3, -0.2, 0.0], [100, 100, 0.0]])
    u, v, z = project(P, R, t, K)
    assert np.allclose(u[:2], [32, 32 + 0.3 * 50 / 5]) and np.allclose(z, 5.0)   # z=5：像素坐标还要除以深度
    view = CameraView(image="x.JPG", width=64, height=48, intrinsics=K, extrinsics=np.hstack([R, t[:, None]]))
    mask = crop_mask(P, view, (0, 0, 64, 48))
    assert mask.tolist() == [True, True, False]
    Rc, tc, Kc, W, H = crop_camera(view, (16, 12, 48, 36), scale=2.0)
    assert (W, H) == (64, 48) and np.isclose(Kc[0, 2], 32) and np.isclose(Kc[1, 2], 24)  # 裁剪区域中心
    u2, v2, _ = project(P[1:2], Rc, tc, Kc)
    assert abs(u2[0] - (32 + 0.3 * 50 / 5 - 16) * 2) < 1e-6


def test_turbo_and_height_colors():
    assert turbo(np.array([0.0, 1.0])).shape == (2, 3)
    P = np.array([[0, 0, -1.0], [0, 0, 1.0]])
    c = color_by_height(P, -1, 1)
    assert c.shape == (2, 3) and c.dtype == np.uint8 and not np.array_equal(c[0], c[1])


def test_to_pil_roundtrip():
    from sota_real_3d_reconstruction.viz.compose import to_pil

    img = np.random.default_rng(0).uniform(0, 1, (4, 6, 3))
    pil = to_pil(img)
    assert isinstance(pil, Image.Image) and pil.size == (6, 4)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
