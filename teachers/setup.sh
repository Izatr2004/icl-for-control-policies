#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-cpu}" in
  cpu|cu124) torch_index="https://download.pytorch.org/whl/${1:-cpu}" ;;
  *) echo "Usage: bash teachers/setup.sh [cpu|cu124]" >&2; exit 2 ;;
esac

upstream=.local/ManiSkill
revision=a4a4f9272ad64b1564035874b605ceb687b63ed8
mkdir -p "$upstream"
if [[ ! -d "$upstream/.git" ]]; then
  git init -q "$upstream"
fi
if [[ "$(git -C "$upstream" rev-parse HEAD 2>/dev/null || true)" != "$revision" ]]; then
  git -C "$upstream" fetch --depth 1 https://github.com/mani-skill/ManiSkill.git "$revision"
  git -C "$upstream" checkout --detach "$revision"
fi

uv_bin="${ICL_UV:-uv}"
"$uv_bin" venv --allow-existing --python 3.11 .venv
"$uv_bin" pip install --python .venv/bin/python --reinstall-package torch \
  --index-url "$torch_index" torch==2.6.0
"$uv_bin" pip install --python .venv/bin/python \
  numpy==1.26.4 sapien==3.0.3 opencv-python==4.11.0.86 tensorboard transformers==4.49.0 -e "$upstream"
"$uv_bin" pip freeze --python .venv/bin/python > .local/packages.txt
