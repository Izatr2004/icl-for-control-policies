#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
uv_bin="${ICL_UV:-uv}"
venv=.local/mujoco-oc/venv
"$uv_bin" venv --allow-existing --python 3.11 "$venv"
"$uv_bin" pip install --python "$venv/bin/python" --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
"$uv_bin" pip install --python "$venv/bin/python" \
    'ocbench @ git+https://github.com/seohongpark/ocbench.git@ab6a2c2602b9ac2196e786aea7b7fab2fe779d98' \
    'mujoco==4.0.1' 'dm-control==1.0.52' 'stable-baselines3==2.7.1' 'shapely==2.1.2'
