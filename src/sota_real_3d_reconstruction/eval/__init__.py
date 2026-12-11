"""跑基准：构建重建缓存、汇总指标、纯推理计时、生成报告截图。"""

from sota_real_3d_reconstruction.eval.report_assets import render_aligned_overlay, render_report_assets, render_result
from sota_real_3d_reconstruction.eval.runner import build_cache, evaluate_cache, print_table, stability_check
from sota_real_3d_reconstruction.eval.timing import benchmark_vggt, time_calls

__all__ = [
    "benchmark_vggt", "build_cache", "evaluate_cache", "print_table", "render_aligned_overlay",
    "render_report_assets", "render_result", "stability_check", "time_calls",
]
