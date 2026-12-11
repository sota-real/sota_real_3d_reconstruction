"""表面重建方案（输入点云 / RGB-D，输出带顶点色的 open3d TriangleMesh）。

    poisson.py   Open3D Poisson（快速预览）+ 平滑/简化优化版
    tsdf.py      Open3D 均匀 TSDF（legacy）与 VoxelBlockGrid（Tensor 稀疏 TSDF）
    meshlab.py   PyMeshLab（MeshLab 2025.7）：Screened Poisson（采用）、RIMLS（已弃用）
    nksr.py      NVIDIA 神经核表面重建
    common.py    网格清理、顶点色回填、按距离裁掉 Poisson 封口外壳

实测结论与参数见 docs/report.md §4。
"""

from sota_real_3d_reconstruction.surface.common import clean_mesh, keep_large_components, load_glb_mesh, recolor_mesh, trim_far_geometry

__all__ = ["clean_mesh", "keep_large_components", "load_glb_mesh", "recolor_mesh", "trim_far_geometry"]
