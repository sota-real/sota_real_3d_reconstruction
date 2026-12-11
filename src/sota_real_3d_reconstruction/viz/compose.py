"""多联图拼接与配色。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def to_pil(img: np.ndarray) -> Image.Image:
    """[0,1] float -> PIL RGB。"""
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))


def font(size: int) -> ImageFont.FreeTypeFont:
    """优先 DejaVu，其次 Noto CJK（中文标签），都没有则退回默认位图字体。"""
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def compose(panels: list[tuple[Image.Image, str]], path, gap: int = 16, label_h: int = 48) -> Image.Image:
    """把 [(图片, 标签)] 横向拼成白底大图并保存。"""
    f = font(26)
    W = sum(p[0].width for p in panels) + gap * (len(panels) + 1)
    H = max(p[0].height for p in panels) + label_h + 2 * gap
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    x = gap
    for img, text in panels:
        canvas.paste(img, (x, gap))
        d = ImageDraw.Draw(canvas)
        tw = d.textlength(text, font=f)
        d.text((x + (img.width - tw) / 2, gap + img.height + 10), text, fill=(20, 20, 20), font=f)
        x += img.width + gap
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, optimize=True)
    print("  ->", path.name, canvas.size)
    return canvas


def turbo(t: np.ndarray) -> np.ndarray:
    """简化 turbo 色带（蓝-青-绿-黄-红），t∈[0,1] -> (N,3) uint8。"""
    t = np.clip(np.asarray(t, float), 0, 1)[:, None]
    r = np.clip(1.5 - np.abs(4 * t - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * t - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * t - 1), 0, 1)
    return (np.concatenate([r, g, b], 1) * 255).astype(np.uint8)


def color_by_height(P: np.ndarray, zlo: float | None = None, zhi: float | None = None) -> np.ndarray:
    """按 z 高度着色；默认取本点云 2%–98% 分位，跨方案对比时应传入统一的 (zlo, zhi)。"""
    z = P[:, 2]
    if zlo is None or zhi is None:
        zlo, zhi = np.percentile(z, [2, 98])
    return turbo((z - zlo) / max(zhi - zlo, 1e-9))


def depth_colors(P: np.ndarray) -> np.ndarray:
    """按相机系 z 深度着色（蓝->橙），用于无 RGB 的稠密点云（ZipMap / ABot）。"""
    z = P[:, 2]
    lo, hi = np.percentile(z, [2, 98])
    t = np.clip((z - lo) / max(hi - lo, 1e-9), 0, 1)
    return np.stack([80 + 150 * t, 140 + 80 * t, 230 - 120 * t], 1).astype(np.uint8)
