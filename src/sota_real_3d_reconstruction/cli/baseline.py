"""``sota-real-3d-reconstruction baseline <method>``：分发到 ZipMap / ABot-Recon / GLUEMAP / DA3 / Any3R 适配器。"""

from __future__ import annotations

import argparse


def add_parser(sub) -> None:
    p = sub.add_parser("baseline", help="其他位姿/点云方案（zipmap | abot | gluemap | da3 | any3r）")
    methods = p.add_subparsers(dest="method", required=True)

    from sota_real_3d_reconstruction.registry import load_adapter
    for name in ("any3r", "zipmap", "abot", "gluemap", "da3"):
        load_adapter(name).add_parser(methods)
