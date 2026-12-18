"""项目内固定路径。全部可用环境变量覆盖，便于换机器 / 换权重目录。

目录契约（详见 AGENTS.md §4）：
- 共享数据 ``data/``、共享文档 ``docs/``、公共代码 ``src/``；
- 每个方案一个自包含目录 ``methods/<name>/``（adapter.py / method.json / README / paper / results /
  data / outputs / weights 都在里面）。

环境变量（前缀 ``SOTA_REAL_3D_RECONSTRUCTION``）：
    ..._OUTPUT      共享运行产物根目录（默认 ``<项目>/outputs``）
    ..._OUTPUTS     覆盖各方案运行产物根目录（默认 ``methods/<name>/outputs``）
    ..._CACHE       重建缓存 pickle（默认 ``<OUTPUT>/cache/recon_cache.pkl``）
    ..._WEIGHTS     第三方权重根目录（默认 ``<项目>/weights``，各方案权重为其子目录）
    ..._VGGT_CKPT   VGGT-Omega 权重（默认 ``<WEIGHTS>/vggt-omega/vggt_omega_1b_512.pt``）
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_PREFIX = "SOTA_REAL_3D_RECONSTRUCTION"
# 方案目录 / method.json.name 必须匹配的命名规范（snake_case，可作 Python 标识符）
METHOD_NAME_PATTERN = r"^[a-z][a-z0-9_]*$"

PROJECT_ROOT = Path(__file__).resolve().parents[2]          # src/sota_real_3d_reconstruction/paths.py -> 项目根
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = PROJECT_ROOT / "docs"

OUTPUT_DIR = Path(os.environ.get("SOTA_REAL_3D_RECONSTRUCTION_OUTPUT", PROJECT_ROOT / "outputs"))
WEIGHTS_DIR = Path(os.environ.get("SOTA_REAL_3D_RECONSTRUCTION_WEIGHTS", PROJECT_ROOT / "weights"))
CACHE_FILE = Path(os.environ.get("SOTA_REAL_3D_RECONSTRUCTION_CACHE", OUTPUT_DIR / "cache" / "recon_cache.pkl"))
VGGT_CHECKPOINT = Path(os.environ.get(
    "SOTA_REAL_3D_RECONSTRUCTION_VGGT_CKPT", WEIGHTS_DIR / "vggt-omega" / "vggt_omega_1b_512.pt"))

# 两个固定数据集：14 张全量 / 7 帧 lite 子集（scripts/make_lite.py 生成）
SET_NAMES = ("images", "images_lite")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".JPG", ".JPEG", ".png", ".PNG")


def docs_dir() -> Path:
    return DOCS_DIR


def figures_dir() -> Path:
    return DOCS_DIR / "figures"


def metrics_dir() -> Path:
    return DOCS_DIR / "metrics" / "raw"


def methods_dir() -> Path:
    """所有方案目录的根：``methods/<name>/``。"""
    return PROJECT_ROOT / "methods"


def method_dir(name: str) -> Path:
    return methods_dir() / name


def method_outputs_dir(name: str) -> Path:
    """方案运行产物目录（默认 ``methods/<name>/outputs``，已 gitignore）。"""
    value = os.environ.get(f"{ENV_PREFIX}_OUTPUTS")
    base = Path(value).expanduser() if value else methods_dir()
    return base / name / "outputs" if value else method_dir(name) / "outputs"


def method_weights_dir(name: str) -> Path:
    """方案权重目录：本项目的权重统一放在共享 ``weights/<name>``（大文件软链，env ``..._WEIGHTS`` 覆盖）。"""
    return WEIGHTS_DIR / name


def method_results_dir(name: str) -> Path:
    """方案指标归档目录（默认 ``methods/<name>/results``，入库，report 的唯一输入）。"""
    return method_dir(name) / "results"


def all_method_outputs_dirs() -> list[Path]:
    """已存在方案目录的产物目录列表（供 calibration / compare 等扫描 npz）。"""
    base = methods_dir()
    if not base.is_dir():
        return []
    return [method_outputs_dir(p.name) for p in sorted(base.iterdir())
            if p.is_dir() and not p.name.startswith("_")]


def shared_outputs_dir() -> Path:
    """跨方案共享缓存 / 中间产物目录（默认 ``<项目>/outputs``，env ``..._OUTPUT`` 覆盖）。"""
    return OUTPUT_DIR


def set_dir(set_name: str) -> Path:
    return DATA_DIR / set_name


def sample_images(set_name: str) -> list[Path]:
    """按文件名排序返回某数据集的全部图像；也允许直接传一个目录路径。"""
    directory = Path(set_name) if Path(set_name).is_dir() else set_dir(set_name)
    paths = sorted(p for ext in IMAGE_SUFFIXES for p in directory.glob(f"*{ext}"))
    if not paths:
        raise FileNotFoundError(f"数据集 {set_name} 没有图像: {directory}")
    return paths


def baseline_code_dir(name: str) -> Path | None:
    """第三方方案源码目录（ZipMap / ABot-Recon 未打包，以 clone 方式使用）。

    优先级：环境变量 ``SOTA_REAL_3D_RECONSTRUCTION_<NAME>_DIR``（name 大写、``-`` 换成 ``_``，如 ``SOTA_REAL_3D_RECONSTRUCTION_ABOT_RECON_DIR``）
    > ``<项目>/third_party/<name>``。
    """
    env = os.environ.get("SOTA_REAL_3D_RECONSTRUCTION_" + name.upper().replace("-", "_") + "_DIR")
    for candidate in (Path(env) if env else None, PROJECT_ROOT / "third_party" / name):
        if candidate is not None and candidate.is_dir():
            return candidate
    return None


def weights_subdir(name: str) -> Path:
    return method_weights_dir(name)
