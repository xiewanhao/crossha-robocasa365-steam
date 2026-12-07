#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON_BIN:-python}"
sync_repo() {
  url="$1" dir="$2" sha="$3"
  if [[ ! -d "$dir/.git" ]]; then
    mkdir -p "$(dirname "$dir")"
    git init "$dir"
    git -C "$dir" remote add origin "$url"
    git -C "$dir" fetch --depth 1 origin "$sha"
    git -C "$dir" checkout --detach FETCH_HEAD
  fi
  if [[ "$(git -C "$dir" rev-parse HEAD)" != "$sha" ]]; then
    printf 'Use a clean checkout or the required revision for %s\n' "$dir" >&2
    exit 1
  fi
}
sync_repo https://github.com/ARISE-Initiative/robosuite.git upstream/robosuite 5ce6643f3092639d08f7b0f90ed1c6a84f50552c
sync_repo https://github.com/robocasa/robocasa.git upstream/RoboCasa365 e1e5355827e76b937255d252d053017e9a225bbd
sync_repo https://github.com/facebookresearch/sam2.git upstream/sam2 2b90b9f5ceec907a1c18123530e92e794ad901a4
sync_repo https://github.com/mhamilton723/FeatUp.git upstream/FeatUp 6b5a6c0e91f75e69194807128dcbc39c3084a30d
sync_repo https://github.com/ShaneHuangHZ/CAPNet.git upstream/CAPNet bc01ed39cfac511d9fde26f4a1e703792dbaca12
sync_repo https://github.com/facebookresearch/dinov2.git upstream/dinov2 7764ea0f912e53c92e82eb78a2a1631e92725fc8
"$py" -m pip install -e upstream/robosuite -e upstream/RoboCasa365
"$py" -m pip install -r requirements-v1.txt
if [[ "${DOWNLOAD_KITCHEN_ASSETS:-0}" == 1 ]]; then
  "$py" -m robocasa.scripts.setup_macros
  "$py" -m robocasa.scripts.download_kitchen_assets
fi
