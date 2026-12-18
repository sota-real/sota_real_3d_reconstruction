"""静态冒烟测试：路径助手 / registry 汇总 / CLI summary（不加载模型）。"""

from __future__ import annotations

import json

from sota_real_3d_reconstruction import __version__
from sota_real_3d_reconstruction.cli.main import write_summary
from sota_real_3d_reconstruction.paths import (
    methods_dir,
    method_outputs_dir,
    method_results_dir,
    method_weights_dir,
)
from sota_real_3d_reconstruction.registry import collect_metrics, list_methods


def test_version():
    assert __version__


def test_paths_point_into_repo():
    base = methods_dir()
    assert base.is_dir()
    assert method_outputs_dir("demo") == base / "demo" / "outputs"
    assert method_results_dir("demo") == base / "demo" / "results"
    assert method_weights_dir("demo").name == "demo"


def test_list_methods():
    methods = list_methods()
    assert methods and all(m.adapter == "adapter.py" for m in methods)


def test_collect_metrics(tmp_path):
    method = tmp_path / "demo_method"
    (method / "results").mkdir(parents=True)
    (method / "method.json").write_text(
        json.dumps({"name": "demo_method", "display_name": "Demo", "status": "candidate", "license": "MIT"}),
        encoding="utf-8",
    )
    (method / "adapter.py").write_text("def run():\n    return None\n", encoding="utf-8")
    (method / "results" / "metrics.json").write_text(json.dumps({"acc": 0.4}), encoding="utf-8")
    summary = collect_metrics(tmp_path)
    assert summary["demo_method"]["acc"] == 0.4


def test_write_summary(tmp_path, monkeypatch):
    from sota_real_3d_reconstruction import paths

    monkeypatch.setattr(paths, "metrics_dir", lambda: tmp_path)
    target = write_summary()
    assert target == tmp_path / "summary.json"
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["version"] == __version__
    assert "vggt_omega" in payload["methods"]
