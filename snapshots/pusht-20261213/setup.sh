#!/usr/bin/env bash
# From a clean Linux checkout. For the native BF16 snapshot and CPU audits.
set -euo pipefail
cd "$(dirname "$0")/../.."
here=snapshots/pusht-20261213
case "${PUSHT_CUDA:-cu124}" in
  cu124) wheel=cu124; torch=2.6.0; requirements="$PWD/$here/requirements-cu124.txt" ;;
  cu128) wheel=cu128; torch=2.7.0; requirements="$PWD/experiments/maniskill_15s/standardized/requirements-cu128.txt" ;;
  *) echo "Expected cu124 or cu128" >&2; exit 2 ;;
esac
export UV_CONCURRENT_BUILDS=1 UV_CONCURRENT_INSTALLS=2 UV_CONCURRENT_DOWNLOADS=3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
uv_bin="${ICL_UV:-uv}"
rev=a4a4f9272ad64b1564035874b605ceb687b63ed8
src=.local/ManiSkill
if [[ ! -d "$src/.git" ]]; then
  git init -q "$src"
fi
if ! git -C "$src" rev-parse --verify HEAD >/dev/null 2>&1; then
  git -C "$src" fetch --depth 1 https://github.com/mani-skill/ManiSkill.git "$rev"
  git -C "$src" checkout --detach "$rev"
fi
if [[ "$(git -C "$src" rev-parse HEAD)" != "$rev" ]]; then
  echo "ManiSkill revision differs from $rev. Use a clean snapshot checkout." >&2
  exit 1
fi
"$uv_bin" venv --allow-existing --python 3.11 .venv
# Only torch comes from the PyTorch index. The second command resolves all
# dependencies, including NVIDIA wheels, against the recorded environment.
"$uv_bin" pip install --python .venv/bin/python --no-deps --index-url "https://download.pytorch.org/whl/$wheel" "torch==$torch+$wheel"
"$uv_bin" pip install --python .venv/bin/python -r "$requirements" -e "$src"
"$uv_bin" pip check --python .venv/bin/python
.venv/bin/python - <<'PY'
from importlib.metadata import version
for name in ("torch", "mani_skill", "sapien", "transformers", "tokenizers", "numpy", "gymnasium"):
    print(name, version(name))
PY
