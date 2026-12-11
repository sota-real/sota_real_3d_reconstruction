"""缓存与结果文件读写。

- ``recon_cache.pkl``：``{数据集: {方法: ReconstructionResult}}``，避免重复跑模型。
- ``cloud_<method>_<set>.npz``：基线方案导出的点云 + 相机中心，供统一对比图复用。
- 旧版缓存由 ``scene_reconstruction`` 模块生成，这里用兼容的 Unpickler 把类名映射到新包。
"""

from __future__ import annotations

import io
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from sota_real_3d_reconstruction.paths import CACHE_FILE

# 旧模块名 -> 新模块名（历史缓存里可能是 scene_reconstruction / recon_bench / recon_lab / recon_lab_pipeline 的类路径）
_LEGACY_MODULE_PREFIXES = {
    "scene_reconstruction": "sota_real_3d_reconstruction.types",
    "surface_refine": "sota_real_3d_reconstruction.viz.raster",
    "recon_bench": "sota_real_3d_reconstruction",
    "recon_lab_pipeline": "sota_real_3d_reconstruction",
    "recon_lab": "sota_real_3d_reconstruction",
}


class _TolerantUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        for old, new in _LEGACY_MODULE_PREFIXES.items():
            if module == old or module.startswith(old + "."):
                module = new + module[len(old):]
                break
        return super().find_class(module, name)


def load_pickle(path: str | Path) -> Any:
    with open(path, "rb") as f:
        return _TolerantUnpickler(f).load()


def save_pickle(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    return path


def load_cache(path: str | Path | None = None) -> dict:
    """读取重建缓存；不存在时给出明确提示而不是让调用方各自处理。"""
    path = Path(path) if path else CACHE_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到重建缓存 {path}，先运行 `sota-real-3d-reconstruction evaluate`（会跑 VGGT-Omega 与 COLMAP）")
    return load_pickle(path)


def load_cloud(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """读取基线导出的 npz，返回 ``(points, centers)``。"""
    data = np.load(path)
    return data["points"], data["centers"]


def load_cloud_dict(path: str | Path) -> dict:
    """读取基线导出的 npz 全部字段（points / centers，可选 intrinsics / width / height）。"""
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def save_cloud(path: str | Path, points: np.ndarray, centers: np.ndarray,
               intrinsics: np.ndarray | None = None, width: int | None = None, height: int | None = None) -> Path:
    """保存点云 + 相机中心；有内参时一并保存，供标定对比使用。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {}
    if intrinsics is not None:
        extra["intrinsics"] = np.asarray(intrinsics)
        extra["width"] = np.int64(width)
        extra["height"] = np.int64(height)
    np.savez_compressed(path, points=np.asarray(points), centers=np.asarray(centers), **extra)
    return path


def save_json(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default))
    return path


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"不可 JSON 序列化: {type(o)}")


def pickle_bytes(obj: Any) -> bytes:
    buf = io.BytesIO()
    pickle.dump(obj, buf)
    return buf.getvalue()
