"""纯 numpy 光栅化（可复现、无需 OpenGL 上下文）。"""

from __future__ import annotations

import numpy as np
from PIL import Image

from sota_real_3d_reconstruction.surface.common import or_default_colors
from sota_real_3d_reconstruction.viz.camera import project


def render_points(P: np.ndarray, C8: np.ndarray, R, t, K, W: int, H: int,
                  radius: int = 2, ss: int = 2, bg: float = 0.78) -> np.ndarray:
    """方形点元光栅化，返回 (H,W,3) float [0,1]。

    ss 倍超采样；近->远排序后每个像素取最近点（``np.unique`` 首次出现）；再 LANCZOS 缩回 W×H。
    """
    Ws, Hs = W * ss, H * ss
    Ks = np.asarray(K, np.float64).copy()
    Ks[0] *= ss
    Ks[1] *= ss
    u, v, z = project(P, R, t, Ks)
    ok = z > 1e-6
    px = np.round(u - 0.5).astype(np.int64)
    py = np.round(v - 0.5).astype(np.int64)
    ok &= (px >= 0) & (px < Ws) & (py >= 0) & (py < Hs)
    px, py, z = px[ok], py[ok], z[ok]
    col = np.asarray(C8)[ok].astype(np.float32) / 255.0
    order = np.argsort(z, kind="stable")                     # 近 -> 远：np.unique 取首次出现，即最近的点
    px, py, col = px[order], py[order], col[order]
    offs = np.arange(-radius, radius + 1)
    dx, dy = np.meshgrid(offs, offs)
    dx, dy = dx.ravel(), dy.ravel()
    Wp, Hp = Ws + 2 * radius, Hs + 2 * radius                # 四周留白，避免越界
    keys = ((py[:, None] + dy[None, :] + radius) * Wp + (px[:, None] + dx[None, :] + radius)).ravel()
    _, first = np.unique(keys, return_index=True)
    img = np.full((Hp * Wp, 3), bg, np.float32)
    img[keys[first]] = col[first // len(dx)]
    img = img.reshape(Hp, Wp, 3)[radius: radius + Hs, radius: radius + Ws]
    small = np.asarray(Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((W, H), Image.LANCZOS))
    return small.astype(np.float32) / 255.0


def render_mesh(mesh, R, t, K, W: int, H: int) -> np.ndarray:
    """RaycastingScene 光栅化：顶点色插值 + 头灯/顶光着色，返回 (H,W,3) float [0,1]。"""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    vv, uu = np.mgrid[0:H, 0:W]
    d = np.stack(
        [(uu.ravel() + 0.5 - K[0, 2]) / K[0, 0], (vv.ravel() + 0.5 - K[1, 2]) / K[1, 1], np.ones(W * H)], -1)
    dw = d @ R
    dw /= np.linalg.norm(dw, axis=1, keepdims=True)
    C = -R.T @ t
    rays = o3d.core.Tensor(np.concatenate([np.tile(C, (W * H, 1)), dw], 1).astype(np.float32))
    ans = scene.cast_rays(rays)
    hit = np.isfinite(ans["t_hit"].numpy())
    pid = ans["primitive_ids"].numpy()[hit]
    uv = ans["primitive_uvs"].numpy()[hit]
    nrm = ans["primitive_normals"].numpy()[hit]
    tri = np.asarray(mesh.triangles)
    vc = or_default_colors(mesh)
    w = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], 1)
    color = np.clip((vc[tri[pid]] * w[:, :, None]).sum(1), 0, 1)
    up = -R[1]
    light = dw[hit] * -1.0 + 0.6 * up
    light /= np.linalg.norm(light, axis=1, keepdims=True)
    shade = 0.35 + 0.65 * np.abs((nrm * light).sum(1))
    img = np.ones((H * W, 3), np.float32)
    img[hit.ravel()] = color * shade[:, None]
    return img.reshape(H, W, 3)
