"""其他位姿 / 点云方案的适配器（每个方案一个模块，统一输出 :class:`ReconstructionResult`）。

    zipmap.py   ZipMap（CVPR 2026，线性时间状态化重建 + TTT），源码以 clone 方式引入
    abot.py     ABot-Recon（高德，12 帧局部窗口），源码 + 权重来自 ModelScope
    gluemap.py  GLUEMAP（CVPR 2026，全局 SfM × 前馈 backbone），只读取其输出的 COLMAP 稀疏模型
    da3.py      Depth Anything 3（前馈深度 + 位姿），独立环境

第三方源码目录通过环境变量 ``SOTA_REAL_3D_RECONSTRUCTION_<NAME>_DIR`` 指定，或放在 ``<项目>/third_party/<name>``；
权重放在 ``<WEIGHTS_DIR>/<name>``，见 scripts/download_weights.sh。
"""

from sota_real_3d_reconstruction.baselines._common import load_reference, prepare_sets, save_cloud

__all__ = ["load_reference", "prepare_sets", "save_cloud"]
