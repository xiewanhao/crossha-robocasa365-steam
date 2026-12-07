#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

py="${PYTHON_BIN:-python}"
stage="${1:?Choose capnet, heads, or both}"
backbone="${2:-}"
work="${STEAM_RUN_DIR:-runs/steam}"
weights="${CAPNET_WEIGHTS_DIR:-runs/capnet_models}"
raw="$work/raw/pretrain"
device="${TRAIN_DEVICE:-cuda}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

case "$stage" in
  capnet|heads|both) ;;
  *) printf 'Unknown training stage: %s\n' "$stage" >&2; exit 2 ;;
esac

if [[ "$device" == cuda* ]]; then
  "$py" -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable in this instance"'
fi
"$py" -m crossha.v1.preflight --capnet-dir "$weights"
asset_args=()
if [[ -n "${ROBOCASA_ASSETS_DIR:-}" ]]; then
  asset_args+=(--assets "$ROBOCASA_ASSETS_DIR")
fi

capnet="$work/capnet"
if [[ "$stage" == capnet || "$stage" == both ]]; then
  "$py" -m crossha.v1.steam_capnet --raw "$raw" --weights "$weights" --out "$capnet" \
    --device "$device" --epochs "${CAPNET_EPOCHS:-100}" --train-frames "${CAPNET_TRAIN_FRAMES:-20000}" \
    --val-frames "${CAPNET_VAL_FRAMES:-2000}" --stride "${CAPNET_TRAIN_STRIDE:-2}" "${asset_args[@]}"
fi

if [[ "$stage" == heads || "$stage" == both ]]; then
  : "${backbone:?Supply the complete local frozen CrossAgent or public OpenHA model directory}"
  test -s "$capnet/ckpt.pth"
  "$py" -m crossha.v1.preflight --backbone "$backbone" --capnet-dir "$weights"
  if [[ ! -e "$capnet/sam2.1_hiera_large.pt" ]]; then
    ln -s "$(cd "$weights" && pwd)/sam2.1_hiera_large.pt" "$capnet/sam2.1_hiera_large.pt"
  fi
  "$py" -m crossha.v1.steam_prepare --raw "$raw" --out "$work/data" --capnet-dir "$capnet" \
    --perception-device "$device" --annotation-fallback --demo-tcp-reference "${asset_args[@]}"
  "$py" -m crossha.v1.steam_prepare --expert "$work/expert_raw" --out "$work/expert_data" --capnet-dir "$capnet" \
    --perception-device "$device" --annotation-fallback "${asset_args[@]}"
  "$py" -m crossha.v1.train --steam-order --epochs 12 30 35 0 --width 512 \
    --data "$work/data" --expert-data "$work/expert_data" --out "$work/model" --backbone "$backbone" --device "$device" \
    --batch "${TRAIN_BATCH:-4}"
fi
