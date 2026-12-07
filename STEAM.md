# SteamInMicrowave experiment

RoboCasa365 v1.0.1 opens the microwave during scene initialization. P-A restores an official demonstration at the end of vegetable placement. P-B starts from a normal target reset. Both protocols then place the bowl in the microwave, close the door and press start. The P-B vegetable-to-bowl and bowl-to-microwave calls share the same placement contract.

## Environment and data

Use an isolated Linux Python environment and run from this repository. `scripts/setup_v1_server.sh` fetches the pinned simulation and perception sources. RoboCasa365 v1.0.1 requires MuJoCo 3.3.1 and NumPy 2.2.5. Supply the CAP-Net author checkpoint and SAM 2.1 Hiera Large checkpoint in `runs/capnet_models/`. The public model and gated original source are described in [V1.md](V1.md).

```bash
python -m crossha.v1.preflight
python -m crossha.v1.steam_data --raw runs/steam/raw --split pretrain
python -m crossha.v1.steam_data --raw runs/steam/raw --split target --episodes 100
python -m crossha.v1.steam_ready --stage capnet
```

Exact demonstration rendering uses the meshes and textures referenced by each saved MJCF. Native environment resets also read object and fixture definitions. P-B samples from the complete default object catalog. Install that catalog with the official kitchen asset installer or the resumable archive entry point below.

```bash
python -m crossha.v1.assets --install-native \
  --out upstream/RoboCasa365/robocasa/models/assets \
  --archive-cache runs/steam/asset_archives --workers 2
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
MUJOCO_GL=egl python -m crossha.v1.steam_eval --protocol PC \
  --episodes 20 --out runs/steam/open_microwave
MUJOCO_GL=egl python -m crossha.v1.steam_eval --protocol PB --split pretrain \
  --episodes 500 --out runs/steam/expert_rollouts --expert-out runs/steam/expert_raw
bash scripts/train_steam_server.sh capnet
bash scripts/train_steam_server.sh heads /path/to/frozen-backbone
```

S0 reports each invocation and the official success predicate. It uses true fields, scripted base alignment and OSC pose tracking. Official demonstration action playback has its own entry and result files. Inspect both S0 protocols before the head-training comparison.

P-C uses the official `OpenMicrowave` atomic task, whose door starts closed. Keep its success counts separate from P-A and P-B. The pinned `MicrowaveThawing` class also starts closed, and P-C uses `OpenMicrowave` to isolate the hinge action.

The CAP-Net preparation preserves the frozen image encoders and fits the point encoder, semantic head, centroid offset head and coordinate-bin head. Its image crop uses 644 pixels to align with DINOv2's 14-pixel patch grid. The target kitchen split is held for evaluation. Training samples every second simulation frame by default (`CAPNET_TRAIN_STRIDE=2`) and counts eligible camera views toward the observation budget. It saves training progress after each demonstration and resumes with the same sampling and optimization settings. Set `CAPNET_EPOCHS`, `CAPNET_TRAIN_FRAMES` and `CAPNET_VAL_FRAMES` to run a shorter profiling job in a fresh `STEAM_RUN_DIR`.

The training script prepares layout-disjoint composite call shards and runs fields, actions and selector in that order. The action head trains with generated references and paired supervision. The paired inputs are commanded OSC references for S0 experts and measured TCP paths for official pretrain demonstrations. Validation uses references generated from predicted fields. The expert export retains completed calls from pretrain rollouts. Count those calls and verify skill coverage before training. Each stage resumes from its checkpoint with the same data and hyperparameters. Use a fresh `STEAM_RUN_DIR` when switching an older run to measured TCP references.

Start-button shards use the inward normal of the fixture's front panel as the press axis. Prepare older button shards again in a fresh output directory if their metadata lacks `field_convention: inward_panel_normal`.

New scripted captures record OSC block boundaries. Expert preparation samples from those boundaries so each paired reference uses one TCP origin for its entire window.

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

Use `steam_rollout --stage S1`, `S2`, `S3`, `S4` or `S5` for the available truth-replacement profiles. `--gt` accepts individual flags. Keep the same demonstration order and seeds for paired comparisons. `--episode-offset` selects a contiguous range of demonstrations or reset seeds. `--resume` reuses episode reports with matching evaluation settings. The `steam_verify summary` command reports Wilson intervals, subtask end states, learned decision accuracy where available and block latency from per-episode JSON files.

```bash
python -m crossha.v1.steam_verify summary --results runs/steam/s0
python -m unittest discover -s tests -v
```

`steam_prepare --target-eval` writes the held-out policy shards under `test/`. Use `steam_metrics` for field errors and selector/binding accuracy and `steam_capnet --evaluate-only` for held-out perception metrics.

`steam_button` fits an experimental dense RGB-D detector on pretrain demonstrations. Pass its checkpoint with `steam_rollout --button-detector` to evaluate the detector alongside the rollout policy. The trace records dense button detections as `dense_rgbd_button`.
