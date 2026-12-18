"""计时口径（全报告统一）：

- **只计推理（forward）时间**，不含模型加载、预热、图像预处理；
- CUDA 下前后 ``torch.cuda.synchronize()``，取 3 次最小值；
- 预处理单独统计，不计入推理；
- 端到端封装（COLMAP / ABot ``infer`` / GLUEMAP）无法拆分内部预处理，表中标注「端到端」。
"""

from __future__ import annotations

import time
from typing import Callable


def synchronize(device) -> None:
    if str(device).startswith("cuda"):
        import torch

        torch.cuda.synchronize()


def time_calls(fn: Callable[[], object], repeats: int = 3, device=None) -> tuple[float, list[float]]:
    """重复调用 ``fn``，返回 (最小耗时, 全部耗时)。``fn`` 自行负责把结果丢掉。"""
    seconds = []
    for _ in range(repeats):
        if device is not None:
            synchronize(device)
        t0 = time.perf_counter()
        fn()
        if device is not None:
            synchronize(device)
        seconds.append(time.perf_counter() - t0)
    return min(seconds), seconds


def benchmark_vggt(checkpoint=None, device: str = "cuda", sets=("images", "images_lite"),
                   warmup_frames: int = 2, repeats: int = 3) -> dict:
    """VGGT-Omega 纯推理计时：预处理与 forward 分开，不含模型加载与预热。

    返回 ``{数据集: {"frames": n, "preprocess_s": x, "forward_s": y, "total_s": x+y}}``。
    """
    import torch

    from sota_real_3d_reconstruction.paths import VGGT_CHECKPOINT, sample_images
    from sota_real_3d_reconstruction.registry import load_adapter

    vggt = load_adapter("vggt_omega")
    load_vggt_model, preprocess_images = vggt.load_vggt_model, vggt.preprocess_images

    t0 = time.perf_counter()
    model, dev = load_vggt_model(checkpoint or VGGT_CHECKPOINT, device)
    print(f"模型加载 {time.perf_counter() - t0:.1f}s（不计入）")

    with torch.inference_mode():                                        # 预热，不计时
        warm = preprocess_images([str(p) for p in sample_images("images_lite")[:warmup_frames]]).to(dev)
        model(warm)
    synchronize(dev)
    print("预热完成（不计入）")

    summary = {}
    for set_name in sets:
        paths = [str(p) for p in sample_images(set_name)]
        pre, fwd = [], []
        for _ in range(repeats):
            synchronize(dev)
            t = time.perf_counter()
            images = preprocess_images(paths).to(dev)
            synchronize(dev)
            pre.append(time.perf_counter() - t)
            t = time.perf_counter()
            with torch.inference_mode():
                model(images)
            synchronize(dev)
            fwd.append(time.perf_counter() - t)
        summary[set_name] = {"frames": len(paths), "preprocess_s": round(min(pre), 2),
                             "forward_s": round(min(fwd), 2), "total_s": round(min(pre) + min(fwd), 2)}
        print(f"[{set_name}] {len(paths)} 张  预处理 {min(pre):.2f}s  forward {min(fwd):.2f}s  "
              f"合计 {min(pre) + min(fwd):.2f}s")
    return summary


def seconds_per_frame(summary: dict, set_name: str) -> float:
    return summary[set_name]["forward_s"] / max(summary[set_name]["frames"], 1)


def as_table(summary: dict) -> str:
    lines = ["| 数据集 | 帧数 | 预处理 | forward | 合计 | s/帧 |", "|---|---:|---:|---:|---:|---:|"]
    for name, s in summary.items():
        lines.append(f"| {name} | {s['frames']} | {s['preprocess_s']:.2f} s | {s['forward_s']:.2f} s | "
                     f"{s['total_s']:.2f} s | {seconds_per_frame(summary, name):.2f} |")
    return "\n".join(lines)


__all__ = ["as_table", "benchmark_vggt", "seconds_per_frame", "synchronize", "time_calls"]
