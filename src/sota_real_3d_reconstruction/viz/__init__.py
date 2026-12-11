"""统一视觉对比工具。

    camera.py        投影 / 虚拟相机（照片裁剪视角、斜视近景）
    raster.py        numpy 光栅化：点云点元、网格光线投射（无需 OpenGL，可复现）
    open3d_viz.py    Open3D 交互窗口 / 离屏截图、相机视锥体、GLB 导出
    compose.py       多联图拼接、turbo 色带
    unified.py       跨方案统一口径对比图（同一虚拟相机、同一配色、同一对齐）
"""

from sota_real_3d_reconstruction.viz.compose import compose, to_pil
from sota_real_3d_reconstruction.viz.raster import render_mesh, render_points

__all__ = ["compose", "render_mesh", "render_points", "to_pil"]
