"""从 ``data/images`` 生成 7 帧 lite 评测集 ``data/images_lite``。

lite 子集是固定的 7 帧白名单（首段 3 帧 + 中后段 4 帧），与历史评测表一致。
生成目录已在 ``.gitignore`` 中忽略，避免与 ``data/images`` 重复入库。

用法（仓库根目录）::

    python scripts/make_lite.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

LITE_FRAMES = (
    "DSC_0634.JPG",
    "DSC_0635.JPG",
    "DSC_0636.JPG",
    "DSC_0642.JPG",
    "DSC_0643.JPG",
    "DSC_0644.JPG",
    "DSC_0645.JPG",
)


def main() -> int:
    src = DATA_DIR / "images"
    dst = DATA_DIR / "images_lite"
    missing = [name for name in LITE_FRAMES if not (src / name).is_file()]
    if missing:
        print(f"缺少源图：{', '.join(missing)}（先确认 data/images 完整）", file=sys.stderr)
        return 1
    dst.mkdir(parents=True, exist_ok=True)
    for name in LITE_FRAMES:
        shutil.copy2(src / name, dst / name)
    print(f"images_lite: {len(LITE_FRAMES)} 帧 -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
