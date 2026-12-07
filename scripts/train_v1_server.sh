#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON_BIN:-python}"
backbone="${1:?Supply the authorized local CrossAgent-qwen2vl-7b path}"
workspace="${2:-runs/v1_server}"
capnet="${CAPNET_WEIGHTS_DIR:-runs/capnet_models}"
assets="${ROBOCASA_ASSETS_DIR:-$workspace/assets}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
"$py" -m crossha.v1.weights --out "$capnet"
"$py" -m crossha.v1.preflight --backbone "$backbone" --capnet-dir "$capnet"
"$py" -m crossha.v1.cli fetch --raw "$workspace/raw"
"$py" -m crossha.v1.assets --raw "$workspace/raw" --out "$assets"
"$py" -m crossha.v1.cli prepare --raw "$workspace/raw" --out "$workspace/data" --assets "$assets" --capnet-dir "$capnet" --perception-device "${PERCEPTION_DEVICE:-cpu}" --annotation-fallback
"$py" -m crossha.v1.train --data "$workspace/data" --out "$workspace/model" --backbone "$backbone" --device "${TRAIN_DEVICE:-cuda}" --batch "${TRAIN_BATCH:-16}"
