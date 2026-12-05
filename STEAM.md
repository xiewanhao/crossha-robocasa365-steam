# SteamInMicrowave experiment

RoboCasa365 v1.0.1 opens the microwave during scene initialization. P-A restores an official demonstration at the end of vegetable placement. P-B starts from a normal target reset. Both protocols then place the bowl in the microwave, close the door and press start. The P-B vegetable-to-bowl and bowl-to-microwave calls share the same placement contract.

## Environment and data

Use an isolated Linux Python environment and run from this repository. `scripts/setup_v1_server.sh` fetches the pinned simulation and perception sources. Install the official kitchen assets for native resets. Supply the CAP-Net author checkpoint and SAM 2.1 Hiera Large checkpoint in `runs/capnet_models/`. The public model and gated original source are described in [V1.md](V1.md).

```bash
python -m crossha.v1.preflight
python -m crossha.v1.steam_data --raw runs/steam/raw --split pretrain
python -m crossha.v1.steam_data --raw runs/steam/raw --split target --episodes 100
```

The downloader records the data revision before transferring each split. If the distributed parquet lacks annotations, the episode parser can use the pinned RoboCasa labeler on the reconstructed simulation. Validation checks contiguous frame indices, aligned state and action rows, and the P-A object-in-bowl predicate.

## Execution and training

```bash
MUJOCO_GL=egl python -m crossha.v1.steam_eval --protocol replay \
  --raw runs/steam/raw/target --episodes 1 --out runs/steam/replay
MUJOCO_GL=egl python -m crossha.v1.steam_eval --protocol PA \
  --raw runs/steam/raw/target --episodes 50 --out runs/steam/s0
MUJOCO_GL=egl python -m crossha.v1.steam_eval --protocol PB \
  --episodes 50 --out runs/steam/s0
bash scripts/train_steam_server.sh capnet
bash scripts/train_steam_server.sh heads /path/to/frozen-backbone
```

S0 reports each invocation and the official success predicate. It uses true fields, scripted base alignment and OSC pose tracking. Official demonstration action playback has its own entry and result files. Inspect both S0 protocols before the head-training comparison.

The CAP-Net preparation preserves the frozen image encoders and fits the point encoder, semantic head, centroid offset head and coordinate-bin head. Its image crop uses 644 pixels to align with DINOv2's 14-pixel patch grid. The target kitchen split is held for evaluation. Set `CAPNET_EPOCHS`, `CAPNET_TRAIN_FRAMES` and `CAPNET_VAL_FRAMES` to run a shorter profiling job in a fresh `STEAM_RUN_DIR`.

The training script prepares layout-disjoint composite call shards and runs fields, actions and selector in that order. The action labels in this entry come from official demonstration windows. Training against S0 scripted expert windows requires a paired export of the reference and native action trace. Each stage resumes from its checkpoint with the same data and hyperparameters.

```bash
MUJOCO_GL=egl python -m crossha.v1.steam_rollout --protocol PA \
  --raw runs/steam/raw/target --checkpoint runs/steam/model/policy.pt \
  --capnet-dir runs/steam/capnet --perception-device cuda --size 512 \
  --capnet-roi 644 --capnet-points 24576 --out runs/steam/s5
MUJOCO_GL=egl python -m crossha.v1.steam_rollout --protocol PB \
  --checkpoint runs/steam/model/policy.pt --capnet-dir runs/steam/capnet \
  --perception-device cuda --size 512 --capnet-roi 644 --capnet-points 24576 \
  --out runs/steam/s5
```

Rollouts log simulation object proposals, calibrated fixture poses and device state as privileged sources. `--oracle-status` adds the placement predicate and `--sim-part-mask` permits a part-mask fallback. Report official task success separately for each protocol and privilege configuration.
