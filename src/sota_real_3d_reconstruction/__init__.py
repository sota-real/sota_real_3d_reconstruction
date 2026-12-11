"""sota_real_3d_reconstruction：图像 → 相机位姿 → 点云 → 表面重建 的多方案本地对比基准。

包结构（按流水线环节划分）：

    types.py / geometry.py / io.py   公共数据对象、相似变换与对齐、缓存读写
    recon/                           位姿 + 点云：VGGT-Omega、COLMAP、RGB-D 工具
    baselines/                       其他位姿/点云方案适配：ZipMap、ABot-Recon、GLUEMAP、DA3
    metrics/                         统一评估：位姿误差、点云一致性、表面贴合度
    surface/                         表面重建：Open3D Poisson / TSDF / VBGL、PyMeshLab、NKSR
    viz/                             统一视觉对比：光栅化、Open3D 离屏渲染、拼图
    eval/                            跑基准：缓存重建、指标汇总、纯推理计时
    cli/                             命令行入口 ``sota-real-3d-reconstruction <子命令>``

所有方案先转换为统一的 :class:`ReconstructionResult`，再走同一套指标与渲染。
"""

from sota_real_3d_reconstruction.types import CameraView, ReconstructionResult

__version__ = "0.2.0"
__all__ = ["CameraView", "ReconstructionResult", "__version__"]
