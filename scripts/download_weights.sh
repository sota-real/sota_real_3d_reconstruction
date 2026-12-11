#!/usr/bin/env bash
# 下载各方案权重到 $WEIGHTS_DIR（默认 <项目>/weights）。优先魔搭 ModelScope，失败回退 hf-mirror。
#
#   scripts/download_weights.sh vggt     # VGGT-Omega 1B/512（4.3 GB）
#   scripts/download_weights.sh zipmap   # ZipMap checkpoint_aff_inv.pt（5.47 GB）
#   scripts/download_weights.sh abot     # ABot-Recon 代码 + 权重（3.8 GB）
#   scripts/download_weights.sh da3      # Depth Anything 3 DA3-LARGE（1.64 GB）
#   scripts/download_weights.sh any3r     # Any3R（VGGT-Omega 微调，任意相机；4.58 GB）
#   scripts/download_weights.sh all
#
# 环境变量：
#   WEIGHTS_DIR   权重根目录（默认 <项目>/weights）
#   PYTHON_BIN    带有 modelscope / huggingface_hub 的 python（默认：.venv > uv run --extra download > python3）
#   HF_ENDPOINT   HuggingFace 镜像（默认 https://hf-mirror.com）
#
# 说明：VGGT-Omega 在 HuggingFace 上是受限模型（需申请），ModelScope 镜像可直接下载。
set -euo pipefail

PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
WEIGHTS_DIR="${WEIGHTS_DIR:-$PROJECT/weights}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
TARGET="${1:-all}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "$PROJECT/.venv/bin/python" ]]; then
    PYTHON_BIN="$PROJECT/.venv/bin/python"
  elif command -v uv >/dev/null 2>&1; then
    PYTHON_BIN="uv run --project $PROJECT --extra download python"
  else
    PYTHON_BIN=python3
  fi
fi

mkdir -p "$WEIGHTS_DIR"

# fetch <目标目录> <ModelScope repo> <HF repo> <allow_patterns...>
fetch() {
  local dest="$1" ms_repo="$2" hf_repo="$3"; shift 3
  HF_ENDPOINT="$HF_ENDPOINT" WEIGHTS_DIR="$WEIGHTS_DIR" DEST="$dest" MS_REPO="$ms_repo" HF_REPO="$hf_repo" \
    ALLOW="$*" $PYTHON_BIN - <<'PY'
import os, sys
dest, ms_repo, hf_repo = os.environ["DEST"], os.environ["MS_REPO"], os.environ["HF_REPO"]
allow = [p for p in os.environ["ALLOW"].split() if p] or None
local_dir = os.path.join(os.environ["WEIGHTS_DIR"], dest)

def done():
    if allow is None:
        return False
    return all(os.path.exists(os.path.join(local_dir, p.replace("/", os.sep))) for p in allow)

if done():
    print(f"已存在，跳过: {local_dir}")
    sys.exit(0)

errors = []
if ms_repo != "-":
    try:
        from modelscope.hub.snapshot_download import snapshot_download
        print(f"==> ModelScope {ms_repo} -> {local_dir}")
        snapshot_download(ms_repo, local_dir=local_dir, allow_patterns=allow)
        sys.exit(0 if done() else 1)
    except Exception as e:  # noqa: BLE001
        errors.append(f"ModelScope: {e!r}")

if hf_repo != "-":
    try:
        from huggingface_hub import snapshot_download
        print(f"==> HuggingFace({os.environ.get('HF_ENDPOINT', 'default')}) {hf_repo} -> {local_dir}")
        snapshot_download(hf_repo, local_dir=local_dir, allow_patterns=allow)
        sys.exit(0 if done() else 1)
    except Exception as e:  # noqa: BLE001
        errors.append(f"HuggingFace: {e!r}")

print("下载失败：\n  " + "\n  ".join(errors), file=sys.stderr)
sys.exit(1)
PY
}

download_vggt() {
  fetch vggt-omega facebook/VGGT-Omega facebook/VGGT-Omega vggt_omega_1b_512.pt
}
download_zipmap() {
  fetch zipmap coast01/ZipMap coast01/ZipMap checkpoint_aff_inv.pt
}
download_abot() {
  # ModelScope 仓库同时包含 abot_recon 源码包与 abot_recon.safetensors
  fetch abot-recon amap_cvlab/ABot-Recon - \
    abot_recon abot_recon.safetensors configuration.json config.json pyproject.toml
}
download_da3() {
  fetch da3-large - depth-anything/DA3-LARGE model.safetensors config.json preprocessor_config.json
}
download_any3r() {
  # 魔搭无镜像（2026-12-07），走 HuggingFace；本机已下载到 /home/hrzn/D/models/pipline_3D/Any3R，可用软链接复用
  fetch Any3R Jingong/Any3R Jingong/Any3R model.safetensors config.json
}

case "$TARGET" in
  vggt)   download_vggt ;;
  zipmap) download_zipmap ;;
  abot)   download_abot ;;
  da3)    download_da3 ;;
  any3r)  download_any3r ;;
  all)    download_vggt; download_zipmap; download_abot; download_da3; download_any3r ;;
  *) echo "用法: $0 [vggt|zipmap|abot|da3|any3r|all]" >&2; exit 2 ;;
esac

echo "==> 完成，权重目录: $WEIGHTS_DIR"
echo "    运行前设置：export SOTA_REAL_3D_RECONSTRUCTION_WEIGHTS=$WEIGHTS_DIR"
