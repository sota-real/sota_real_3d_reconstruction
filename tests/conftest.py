"""让测试在未安装包时也能 `pytest tests`（把 src 加入 sys.path）。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
