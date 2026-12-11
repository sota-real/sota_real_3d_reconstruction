# 输入 / 输出契约

所有方案都必须落到同一套对象、同一套坐标约定、同一套产物路径，才能横向比较。
新接一个方案前先读这一页；单方案细节见 [methods/](methods/) 与 [surface/](surface/)。

## 1 统一约定

| 项 | 约定 |
|---|---|
| 输入图像 | `data/<set>/*.JPG`，**不做 EXIF 旋转**（所有方法共用同一像素网格） |
| 外参 | `(3,4)` 世界→相机 `[R|t]`，OpenCV 坐标系（x 右、y 下、z 前） |
| 内参 | `(3,3)`，**原图像素**坐标；模型内部缩放 / padding 必须逆变换回来 |
| 深度 | 沿**光轴 z** 的深度；若上游给的是沿光线距离（如 Any3R），适配器负责换算 |
| 尺度 | 各方法只恢复到相似变换；比较前统一 Umeyama 对齐，**不报米制** |
| 点云 | 世界坐标 `(N,3)`，颜色 `(N,3) uint8`（没有颜色就留空并注明） |
| 计时 | 只计 forward（CUDA 同步、3 次最小值）；端到端封装单独标注 |

公共结果对象：`CameraView` / `ReconstructionResult`，定义见
[src/sota_real_3d_reconstruction/types.py](../src/sota_real_3d_reconstruction/types.py)。

## 2 各方案输入 / 输出

「内参」列写的是**是否需要作为输入**；「输出」列只列该方案真正能给出的东西。

| 方案 | 输入 | 内参输入 | 位姿输入 | 输出 | 权重 / 许可 | 适配器 |
|---|---|---|---|---|---|---|
| **VGGT-Omega** | 多视图 RGB | 否（预测） | 否 | 位姿 · 内参 · 深度 + 置信度 · RGB 点云 | 4.3 GB / 研究限制 | `recon/vggt_omega.py` |
| **ZipMap** | 多视图 RGB | 否（预测） | 否 | 位姿 · 内参 · 仿射不变深度 · 点云（无 RGB） | 5.47 GB / 见上游 | `baselines/zipmap.py` |
| **Any3R** | 多视图 RGB + **光线场** | **是**（COLMAP 标定或猜 FOV） | 否 | 位姿 · 沿光线深度 · RGB 点云；**不输出可用内参** | 4.58 GB / **FAIR Noncommercial** | `baselines/any3r.py` |
| **COLMAP** | 多视图 RGB | 否（BA 标定） | 否 | 位姿 · 内参 + 畸变 · 稀疏点（RGB）· track / 重投影 | 无 / BSD | `recon/colmap.py` |
| **GLUEMAP** | 多视图 RGB | 否 | 否 | 位姿 · COLMAP 内参 · SIFT 稀疏点 | 多个 backbone / 见上游 | `baselines/gluemap.py` |
| **ABot-Recon** | 多视图 RGB | 否 | 否 | 位姿 · 点云（无 RGB）；**不输出内参** | 3.8 GB / 见上游 | `baselines/abot.py` |
| **DA3** | 多视图 RGB | 否（预测） | 否 | 深度 + 置信度 · 位姿 · 内参 · 点云 | 1.64 GB / 见上游 | `baselines/da3.py` |

> 标定环节只有 COLMAP（BA，参考）与 VGGT-Omega（前馈预测）进入主表；ZipMap 作为前馈预测的次优参考。
> Any3R 的内参是**输入**，不参与「预测内参」排名。

### 表面 / 网格

| 方案 | 输入 | 输出 |
|---|---|---|
| **PyMeshLab Screened Poisson** | 点云 + 颜色 + 相机光心（定法线朝向） | 网格（顶点色）+ 指标 JSON / GLB |
| **Open3D Poisson** | 点云 + 法线 | 网格 + GLB |
| **TSDF（Uniform / VBGL）** | `CameraView` 的位姿 + 深度 + 内参 + 包围盒 / voxel | 网格 + GLB |
| **NKSR** | 点云 + 法线 | 网格（本机未实测） |

## 3 产物路径

| 产物 | 路径 | 说明 |
|---|---|---|
| 逐方法点云 | `outputs/report_assets/cloud_<method>_<set>[_tag].npz` | 点云 + 相机中心，可能含内参 |
| 逐方法指标 | `outputs/report_assets/<method>_metrics_<set>[_tag].json` | 位姿 / 点云 / 点→面 |
| 标定汇总 | `outputs/calibration.json` · `outputs/colmap_cameras.json` | 内参表与 Any3R 标定输入 |
| 纯推理计时 | `outputs/timing_*.json` | 3 次最小值 |
| 表面网格 | `outputs/surface_<set>_<method>_<roi>.glb` | 可在 MeshLab / 浏览器打开 |
| 表面指标 | `outputs/surface_roi_<roi>_metrics.json` | 点→面中位 / p90 |
| 归档证据 | `docs/metrics/raw/*.json` | 报告引用的原始数据 |
| 报告截图 | `docs/figures/{data,pose,cloud,surface}/` | 报告里引用的图 |

## 4 新增方案时必须回答

1. 输入要不要内参？要不要位姿？要不要相机类型标签？
2. 输出是位姿、深度、点云还是网格？是否有颜色？是否有置信度？
3. 输出的位姿是 world→camera 还是 camera→world？深度是 z 还是光线距离？
4. 权重多大、许可能不能商用？本机能不能跑通？
5. 计时是纯 forward 还是端到端？显存峰值多少？

答不上来的项写「未实测 / 未知」，不要猜。
