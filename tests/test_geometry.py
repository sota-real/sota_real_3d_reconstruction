"""几何工具测试（纯 numpy，不跑任何模型）。pytest 或 ``python tests/test_geometry.py`` 均可。"""

from __future__ import annotations

import numpy as np

from sota_real_3d_reconstruction.geometry import angle_deg, apply_similarity, bbox_diag, canonicalize, umeyama


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([
        [a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
        [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
        [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d],
    ])


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(50, 3))
    s, R, t = 2.3, _random_rotation(rng), np.array([1.0, -2.0, 0.5])
    dst = apply_similarity(src, s, R, t)
    s_hat, R_hat, t_hat = umeyama(src, dst)
    assert abs(s_hat - s) < 1e-6 and angle_deg(R, R_hat) < 1e-4 and np.allclose(t_hat, t, atol=1e-6)
    assert np.allclose(apply_similarity(src, s_hat, R_hat, t_hat), dst, atol=1e-8)


def test_umeyama_rejects_reflection():
    """镜像变换不能用旋转 + 尺量表示：Umeyama 应给出最接近的旋转（det=+1）。"""
    rng = np.random.default_rng(1)
    src = rng.normal(size=(100, 3))
    dst = src * np.array([1, 1, -1.0])                      # 关于 xy 平面镜像
    s, R, t = umeyama(src, dst)
    assert abs(np.linalg.det(R) - 1) < 1e-8 and s > 0


def test_canonicalize_puts_first_camera_at_origin():
    rng = np.random.default_rng(2)
    ext = np.tile(np.eye(4)[:3], (3, 1, 1))
    ext[:, :3, :3] = _random_rotation(rng)
    ext[:, :3, 3] = rng.normal(size=(3, 3))
    points = rng.normal(size=(20, 3))
    new_ext, new_points = canonicalize(ext, points)
    assert np.allclose(new_ext[0], np.eye(4)[:3], atol=1e-8)
    # 第二相机在新世界系（= 第一相机系）下的外参 = E1 · E0⁻¹
    inv0 = np.linalg.inv(np.vstack([ext[0], [0, 0, 0, 1]]))
    expected = (np.vstack([ext[1], [0, 0, 0, 1]]) @ inv0)[:3]
    assert np.allclose(new_ext[1], expected, atol=1e-8)


def test_bbox_diag():
    pts = np.array([[0, 0, 0], [3, 0, 0], [0, 4, 0], [0, 0, 12.0]])
    assert abs(bbox_diag(pts) - 13.0) < 1e-9
    assert bbox_diag(np.zeros((0, 3))) == 1.0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
