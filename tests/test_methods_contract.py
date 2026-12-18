"""方案目录契约测试：校验仓内所有 ``methods/*/method.json`` 合法且命名规范。"""

from __future__ import annotations

from sota_real_3d_reconstruction.registry import iter_method_paths, load_manifest, validate_method_name


def test_method_names_are_snake_case():
    for path in iter_method_paths():
        validate_method_name(path.name)


def test_every_method_manifest_is_valid():
    for path in iter_method_paths():
        info = load_manifest(path)
        assert info.name == path.name
        assert (path / "method.json").is_file()
        assert (path / info.adapter).is_file()
        assert (path / "README.md").is_file()


def test_expected_methods_present():
    names = {path.name for path in iter_method_paths()}
    assert {"vggt_omega", "colmap", "any3r", "zipmap", "abot", "da3", "gluemap",
            "poisson", "tsdf", "meshlab", "nksr"} <= names
