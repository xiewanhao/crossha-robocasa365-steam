"""Fit and audit a dense RGB-D start-button detector for the calibrated microwave."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .observation import points_from_mask


FEATURE_WIDTH = 15


def pixel_features(view, key, fixture):
    whole = view.masks.get(key)
    if whole is None:
        return None
    valid = whole & np.isfinite(view.depth) & (view.depth > 0)
    rows, cols = np.where(valid)
    world = points_from_mask(view, valid)
    local = (world - fixture[:3, 3]) @ fixture[:3, :3]
    panel = (local[:, 0] > 0) & (local[:, 1] < 0)
    if not panel.any():
        return None
    rows, cols, world = rows[panel], cols[panel], world[panel]
    rgb = view.rgb.astype(np.float32) / 255.
    colors = [rgb]
    for sigma in (1., 2.5, 5.):
        colors.append(cv2.GaussianBlur(rgb, (0, 0), sigma))
    features = np.column_stack((4. * local[panel], *(image[rows, cols] for image in colors)))
    return features.astype(np.float32), world, rows, cols


class ButtonPixels(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(FEATURE_WIDTH, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))

    def load(self, path):
        state = torch.load(path, weights_only=True, map_location="cpu")
        self.load_state_dict(state["model"])
        return self.eval()

    @torch.inference_mode()
    def locate(self, samples):
        if not samples:
            return None
        features = np.concatenate([sample[0] for sample in samples])
        world = np.concatenate([sample[1] for sample in samples])
        scores = self(torch.from_numpy(features)).squeeze(-1).sigmoid().numpy()
        peak = int(scores.argmax())
        center = world[peak]
        neighborhood = np.linalg.norm(world - center, axis=1) <= .012
        weights = scores[neighborhood].astype(float) ** 4
        center = np.average(world[neighborhood], axis=0, weights=weights.clip(1e-12))
        return center, float(scores[peak]), world

    def detect(self, views, proposal, fixture):
        samples = [sample for view in views if (sample := pixel_features(view, proposal, fixture)) is not None]
        estimate = self.locate(samples)
        if estimate is None:
            return None
        center, confidence, world = estimate
        cloud = world[np.linalg.norm(world - center, axis=1) <= .034]
        return cloud if confidence >= .5 and len(cloud) >= 24 else None


def dataset(args, group):
    import mujoco

    from .cli import native_assets, split_for
    from .native import fixed_fixture_frame, microwave_button_pose, reset_demo
    from .steam_capnet import BUTTON, part_geometries
    from .steam_data import read_episode
    from .steam_prepare import make_rig

    assets = native_assets(args)
    rng = np.random.default_rng(args.seed)
    tables = []
    for table in sorted((args.raw / "data").rglob("*.parquet")):
        metadata = json.loads((args.raw / "extras" / table.stem / "ep_meta.json").read_text())
        if group == "target" or split_for(metadata["layout_id"]) == group:
            tables.append(table)
    if not tables:
        raise ValueError(f"Missing {group} demonstrations at {args.raw}")
    for index, table in enumerate(tables[:args.episodes], start=1):
        episode = read_episode(args.raw, table)
        rig, microwave = make_rig(episode, assets, args.size)
        try:
            button = part_geometries(rig, microwave)[BUTTON][0]
            key = microwave + ":button"
            # The button is stationary in the fixture frame. Replay the final
            # segment to observe the panel during closing and activation.
            steps = np.linspace(.65, .98, args.frames) * (len(episode.states) - 1)
            for step in np.unique(np.rint(steps).astype(int)):
                reset_demo(rig.model, rig.data, episode.states[step])
                frame = fixed_fixture_frame(rig.model, rig.data, microwave)
                target, _ = microwave_button_pose(rig.model, rig.data, microwave)
                views = rig.frame(int(step), episode.proprio[step]).cameras
                samples = []
                for view in views:
                    candidates = pixel_features(view, key, frame)
                    if candidates is None:
                        continue
                    features, world, rows, cols = candidates
                    seg = view.segmentation[rows, cols]
                    truth = (seg[:, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[:, 0], button)
                    distance = np.linalg.norm(world - target, axis=1)
                    truth &= distance <= .024
                    if group == "train":
                        positive = np.flatnonzero(truth)
                        if not len(positive):
                            continue
                        near = np.flatnonzero(~truth & (distance < .07))
                        far = np.flatnonzero(~truth & (distance >= .07))
                        n = len(positive) * 3
                        indices = np.r_[positive, rng.choice(near, min(n, len(near)), replace=False),
                                       rng.choice(far, min(n, len(far)), replace=False)]
                        yield features[indices], truth[indices]
                    else:
                        samples.append((features, world, truth))
                if group != "train":
                    yield table.stem, int(step), target, samples
        finally:
            rig.close()
        if index % 10 == 0:
            print(json.dumps(dict(group=group, episodes_rendered=index)), flush=True)


def measure(model, validation):
    rows = []
    for episode, step, target, samples in validation:
        hit_pixels = sum(int(truth.sum()) for _, _, truth in samples)
        estimate = model.locate(samples)
        center, confidence, _ = estimate if estimate is not None else (None, None, None)
        error = float(np.linalg.norm(center - target) * 100.) if center is not None else None
        rows.append(dict(episode=episode, step=step, visible=bool(hit_pixels), annotated_pixels=hit_pixels,
                         confidence=confidence, error_cm=error))
    visible = [row for row in rows if row["visible"]]
    errors = [row["error_cm"] for row in visible if row["error_cm"] is not None]
    result = dict(frames=len(rows), visible=len(visible), localized=len(errors),
                  within_1cm=sum(error <= 1. for error in errors),
                  within_2cm=sum(error <= 2. for error in errors),
                  median_cm=float(np.median(errors)) if errors else None)
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Audit a trained detector on target demonstrations")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    if min(args.size, args.frames, args.epochs) < 1 or (args.episodes is not None and args.episodes < 1):
        parser.error("Sizes, budgets and epochs must be positive")
    prefix = "target" if args.checkpoint else "pretrain"
    if not json.loads((args.raw / "source.json").read_text())["path"].startswith(prefix + "/"):
        parser.error(f"This command requires provenance-verified {prefix} demonstrations")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    model = ButtonPixels()
    if args.checkpoint:
        model.load(args.checkpoint)
        summary, rows = measure(model, dataset(args, "target"))
    else:
        from .data import atomic_torch

        batches = list(dataset(args, "train"))
        if not batches:
            raise ValueError("No visible start buttons in pretrain images")
        features, labels = map(np.concatenate, zip(*batches))
        print(json.dumps(dict(train_pixels=len(labels), positive=int(labels.sum()))), flush=True)
        x = torch.from_numpy(features)
        y = torch.from_numpy(labels.astype(np.float32))
        weight = (1. - y.mean()) / y.mean()
        validation = list(dataset(args, "val"))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
        best = (-1, -np.inf)
        for epoch in range(args.epochs):
            model.train()
            for ids in torch.randperm(len(y)).split(1024):
                loss = F.binary_cross_entropy_with_logits(model(x[ids]).squeeze(-1), y[ids], pos_weight=weight)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            summary, rows = measure(model.eval(), validation)
            print(json.dumps(dict(epoch=epoch + 1, **summary)), flush=True)
            median = summary["median_cm"]
            quality = summary["within_2cm"], -median if median is not None else -np.inf
            if quality > best:
                best = quality
                atomic_torch(dict(model=model.state_dict(), size=args.size, epoch=epoch + 1), args.out / "button.pt")
        model.load(args.out / "button.pt")
        summary, rows = measure(model, validation)
    temp = args.out / "metrics.tmp"
    temp.write_text(json.dumps(dict(summary=summary, frames=rows), indent=2))
    temp.replace(args.out / "metrics.json")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
