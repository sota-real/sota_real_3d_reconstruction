"""相机标定（内参）对比：各方法给出的焦距 / 视场角 / 主点，以及它们与参考标定的差异。

- 前馈模型（VGGT-Omega、ZipMap、DA3）自己预测内参；COLMAP 通过 BA 标定；Any3R 把内参当作**输入**。
- 这里的所有量都换算到**原图像素**，视场角按针孔模型 ``2·atan(W/2/fx)`` 计算（畸变模型用其标称焦距）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sota_real_3d_reconstruction.types import ReconstructionResult


def view_intrinsics(view) -> dict:
    """单个视图的内参摘要（原图像素）。"""
    K = np.asarray(view.intrinsics, np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    w, h = view.width, view.height
    return {
        "image": view.name, "fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy),
        "hfov_deg": float(np.degrees(2 * np.arctan(w / 2 / fx))),
        "vfov_deg": float(np.degrees(2 * np.arctan(h / 2 / fy))),
        # 主点相对图心的偏移（% 图像宽高）；针孔模型的合理值应接近 0
        "cx_off_pct": float((cx - w / 2) / w * 100),
        "cy_off_pct": float((cy - h / 2) / h * 100),
    }


def method_intrinsics(intrinsics, width: int, height: int, label: str = "", source: str = "") -> dict:
    """一组 (S,3,3) 内参 -> 方法级摘要（均值 / 标准差 / 视场角）。"""
    K = np.asarray(intrinsics, np.float64)
    fx, fy = K[:, 0, 0], K[:, 1, 1]
    cx, cy = K[:, 0, 2], K[:, 1, 2]
    return {
        "label": label, "source": source, "views": int(len(K)), "width": int(width), "height": int(height),
        "fx_mean": float(fx.mean()), "fy_mean": float(fy.mean()),
        "fx_std_pct": float(fx.std() / fx.mean() * 100) if len(fx) > 1 else 0.0,
        "hfov_deg": float(np.degrees(2 * np.arctan(width / 2 / fx.mean()))),
        "vfov_deg": float(np.degrees(2 * np.arctan(height / 2 / fy.mean()))),
        "cx_off_pct": float(((cx - width / 2) / width * 100).mean()),
        "cy_off_pct": float(((cy - height / 2) / height * 100).mean()),
    }


def result_intrinsics(result: ReconstructionResult, label: str = "") -> dict:
    source = {"vggt": "模型预测", "colmap": "BA 标定（参考）", "zipmap": "模型预测", "da3": "模型预测",
              "any3r": "输入（标定）", "abot": "无（近似）", "gluemap": "网络分辨率，近似"}.get(result.method, "")
    return method_intrinsics(np.stack([v.intrinsics for v in result.views]),
                             result.views[0].width, result.views[0].height, label or result.method, source)


def with_reference_error(rows: dict[str, dict], ref_key: str) -> list[dict]:
    """给每行加上相对参考的焦距误差。"""
    ref = rows[ref_key]
    out = []
    for key, row in rows.items():
        row = dict(row)
        row["key"] = key
        row["focal_rel_err_pct"] = float((row["fx_mean"] - ref["fx_mean"]) / ref["fx_mean"] * 100)
        out.append(row)
    return out


def format_calibration_table(rows: list[dict], ref_key: str) -> str:
    lines = ["| 方法 | 内参来源 | fx (px) | fy (px) | 水平视场 | 垂直视场 | 主点偏移 (x, y) | 焦距误差 vs 参考 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        mark = "（参考）" if r["key"] == ref_key else ""
        lines.append(
            f"| {r['label']}{mark} | {r['source']} | {r['fx_mean']:.0f} ± {r['fx_std_pct']:.2f}% | {r['fy_mean']:.0f} | "
            f"{r['hfov_deg']:.2f}° | {r['vfov_deg']:.2f}° | {r['cx_off_pct']:+.2f}%, {r['cy_off_pct']:+.2f}% | "
            f"{r['focal_rel_err_pct']:+.2f}% |")
    return "\n".join(lines)


def export_any3r_cameras(result: ReconstructionResult, path: str | Path) -> Path:
    """把 COLMAP 标定写成 Any3R ``cameras.json`` 兼容的文件（按图像名索引的逐帧相机）。"""
    cameras = {}
    for v in result.views:
        K = np.asarray(v.intrinsics, np.float64)
        model = (v.camera_model or "PINHOLE").upper()
        dist = list(np.asarray(v.distortion, np.float64)) if v.distortion is not None else []
        if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
            params = [float((K[0, 0] + K[1, 1]) / 2), float(K[0, 2]), float(K[1, 2])] + dist
        else:
            params = [float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])] + dist
        cameras[v.name] = {"model": model, "width": int(v.width), "height": int(v.height), "params": params}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cameras": cameras}, indent=2, ensure_ascii=False))
    print(f"Any3R 标定文件: {path}（{len(cameras)} 个相机，模型 {sorted({c['model'] for c in cameras.values()})}）")
    return path
