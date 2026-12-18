"""表面重建的公共工具：网格清理、顶点色回填、按距离裁掉 Poisson 封口外壳。

各表面方案（Open3D Poisson / TSDF / PyMeshLab / NKSR）已迁移到根级 ``methods/<name>/adapter.py``。
"""

from sota_real_3d_reconstruction.surface.common import clean_mesh, keep_large_components, load_glb_mesh, recolor_mesh, trim_far_geometry

__all__ = ["clean_mesh", "keep_large_components", "load_glb_mesh", "recolor_mesh", "trim_far_geometry"]
