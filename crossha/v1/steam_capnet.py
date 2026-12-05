"""Fine-tune the CAP-Net point encoder and its three heads on RoboCasa truth."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from ..articulation.capnet import CAPNet, recover_pose
from .cli import native_assets, split_for
from .data import atomic_torch
from .native import joint_for, reset_demo
from .steam_data import read_episode
from .steam_prepare import make_rig


DOOR = 4
BUTTON = 3
CORNERS = np.array([(x, y, z) for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)])


def part_geometries(rig, microwave):
    model = rig.model
    joint = joint_for(model, microwave, "door")
    door = int(model.jnt_bodyid[joint])
    descendants = {door}
    for body in range(door+1, model.nbody):
        if model.body_parentid[body] in descendants:
            descendants.add(body)
    door_geoms = np.flatnonzero(np.isin(model.geom_bodyid, list(descendants)) & (model.geom_group == 1))
    button_geoms = [i for i in range(model.ngeom)
                    if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith(microwave + "_start_button")]
    if not len(door_geoms) or not button_geoms:
        raise ValueError(f"Missing CAP-Net door or start-button geoms: {microwave}")
    return {DOOR: (door_geoms, door), BUTTON: (np.asarray(button_geoms), None)}


def part_frame(rig, ids, body):
    model, data = rig.model, rig.data
    if body is None:
        pos = data.geom_xpos[ids[0]]
        rot = data.geom_xmat[ids[0]].reshape(3, 3)
    else:
        pos = data.xpos[body]
        rot = data.xmat[body].reshape(3, 3)
    cubes = model.geom_aabb[ids, :3, None].transpose(0, 2, 1) + CORNERS * model.geom_aabb[ids, None, 3:]
    corners = (cubes @ data.geom_xmat[ids].reshape(-1, 3, 3).transpose(0, 2, 1) + data.geom_xpos[ids, None]).reshape(-1, 3)
    bounds = (corners - pos) @ rot
    center = (bounds.min(0) + bounds.max(0)) / 2.
    return pos + rot @ center, rot.copy(), max(1e-6, np.linalg.norm(np.ptp(bounds, axis=0)))


def point_targets(rig, parts, view, u, v, points, xyz):
    seg = view.segmentation[v, u]
    is_geom = seg[:, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    truth = np.zeros(len(u), np.int64)
    offsets = np.zeros((len(u), 3), np.float32)
    bins = np.zeros((len(u), 3), np.int64)
    camera = view.world_from_camera
    world = xyz @ camera[:3, :3].T + camera[:3, 3]
    xyz_center = (xyz.max(0) + xyz.min(0)) / 2.
    radius = np.linalg.norm(xyz-xyz_center, axis=1).max()
    poses = {}
    for category, (ids, body) in parts.items():
        mask = is_geom & np.isin(seg[:, 0], ids)
        if not mask.any():
            continue
        center, orientation, diagonal = part_frame(rig, ids, body)
        local = (world[mask] - center) @ orientation / diagonal + .5
        bins[mask] = np.clip(np.rint(local * 31), 0, 31).astype(int)
        center_cam = (center-camera[:3, 3]) @ camera[:3, :3]
        offsets[mask] = (center_cam - xyz_center) / radius - points[mask]
        truth[mask] = category
        poses[category] = (center, orientation)
    return truth, offsets, bins, poses, world


def point_loss(output, truth, offsets, bins):
    offset, canonical, semantic = output
    cls_error = F.cross_entropy(semantic, truth, reduction="none")
    focal = ((1.-torch.exp(-cls_error)).square()*cls_error).mean()
    foreground = truth > 0
    if foreground.any():
        guess = canonical.reshape(-1,10,3,32)[foreground, truth[foreground]]
        npc_error = F.cross_entropy(guess.flatten(0,1), bins[foreground].flatten())
        offset_error = F.l1_loss(offset[foreground], offsets[foreground])
    else:
        npc_error = canonical.sum() * 0.
        offset_error = offset.sum() * 0.
    return 17.5*focal + 125.*offset_error + .15*npc_error


def metric_rows(logits, truth, poses, world, rng):
    _, canonical, semantic = logits
    labels = semantic.argmax(1).cpu().numpy()
    chosen = torch.as_tensor(labels, device=canonical.device)
    nocs = canonical.reshape(-1,10,3,32)[torch.arange(len(labels),device=canonical.device),chosen].argmax(-1).cpu().numpy()/31.-.5
    for cat, (position, rotation) in poses.items():
        if (truth == cat).sum() < 12:
            continue
        mask = labels == cat
        fitted = recover_pose(nocs[mask], world[mask], rng) if mask.sum() >= 12 else None
        if fitted is None:
            yield dict(category=cat, matched=False, passes_5deg_5cm=False)
        else:
            transform, _, quality = fitted
            diff = transform[:3,:3] @ rotation.T
            angle = float(np.degrees(np.arccos(np.clip((np.trace(diff)-1.)/2., -1., 1.))))
            translation = float(np.linalg.norm(transform[:3,3]-position)*100.)
            yield dict(category=cat, matched=True, rotation_deg=angle, translation_cm=translation,
                       inlier_ratio=quality, passes_5deg_5cm=(angle <= 5. and translation <= 5.))


def fine_tune(args):
    if not json.loads((args.raw/"source.json").read_text())["path"].startswith("pretrain/"):
        raise ValueError("Use only the pretrain split for CAP-Net fitting and validation")
    groups = {"train": [], "val": []}
    for table in sorted((args.raw/"data").rglob("*.parquet")):
        meta = json.loads((args.raw/"extras"/table.stem/"ep_meta.json").read_text())
        split = split_for(meta["layout_id"])
        if split in groups:
            groups[split].append(table)
    if any(not tables for tables in groups.values()):
        raise ValueError("CAP-Net requires disjoint train and validation layouts")
    torch.manual_seed(args.seed)
    capnet = CAPNet(args.weights, roi_size=args.roi, point_count=args.points, device=args.device)
    state = torch.load(args.weights/"ckpt.pth", weights_only=True, map_location="cpu")["model_state_dict"]
    params = {}
    for name, tensor in capnet.points.s.items():
        if tensor.is_floating_point() and name.endswith((".weight", ".bias")):
            params[name] = torch.nn.Parameter(tensor.clone())
    capnet.points.s.update(params)
    optimizer = torch.optim.AdamW(params.values(), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=True)
    resume_file = args.out/"resume.pt"
    start, best = 0, float("inf")
    configuration = dict(episodes={k:[t.name for t in v] for k,v in groups.items()}, roi=args.roi, points=args.points,
                         seed=args.seed, lr=args.lr, batch=args.batch, size=args.size, stride=args.stride,
                         train_frames=args.train_frames,val_frames=args.val_frames,warmup_epochs=args.warmup_epochs)
    if resume_file.exists():
        previous = torch.load(resume_file, weights_only=True, map_location=args.device)
        if previous["configuration"] != configuration:
            raise ValueError("CAP-Net resume configuration changed, choose a new output directory")
        with torch.no_grad():
            for name, tensor in previous["parameters"].items():
                params[name].copy_(tensor)
        optimizer.load_state_dict(previous["optimizer"])
        start, best = previous["epoch"], previous["best"]
    for epoch in range(start, args.epochs):
        rng = np.random.default_rng(args.seed + epoch)
        for group in optimizer.param_groups:
            group["lr"]=args.lr*min(1.,(epoch+1)/max(1,args.warmup_epochs))
        training = run_frames(args, capnet, groups["train"], rng, args.train_frames, optimizer)
        validation = run_frames(args, capnet, groups["val"], np.random.default_rng(args.seed), args.val_frames)
        result = dict(epoch=epoch+1, train=training, val=validation)
        print(json.dumps(result), flush=True)
        with (args.out/"metrics.jsonl").open("a") as out:
            out.write(json.dumps(result) + "\n")
        if validation["loss"] < best:
            best = validation["loss"]
            state.update({name:p.detach().cpu().clone() for name,p in params.items()})
            atomic_torch(dict(model_state_dict=state, epoch=epoch+1), args.out/"ckpt.pth")
        atomic_torch(dict(parameters={name:p.detach().cpu() for name,p in params.items()}, optimizer=optimizer.state_dict(),
                          epoch=epoch+1, best=best, configuration=configuration), resume_file)


def run_frames(args, capnet, tables, rng, budget, optimizer=None):
    assets = native_assets(args)
    losses, metrics = [], []
    if optimizer is not None:
        optimizer.zero_grad()
    for i in rng.permutation(len(tables)):
        episode = read_episode(args.raw, tables[i])
        rig, microwave = make_rig(episode, assets, args.size)
        try:
            parts = part_geometries(rig, microwave)
            for frame in range(0, len(episode.states), args.stride):
                reset_demo(rig.model, rig.data, episode.states[frame])
                packet = rig.frame(frame, episode.proprio[frame])
                for view in packet.cameras:
                    mask = view.masks.get(microwave+":door")
                    if mask is None:
                        continue
                    sample = capnet.sample_inputs(view.rgb, view.depth, view.intrinsics, mask, rng)
                    if sample is None:
                        continue
                    points, feat, xyz, u, v = sample
                    truth, offsets, bins, poses, world = point_targets(rig, parts, view, u, v, points, xyz)
                    if not poses:
                        continue
                    device = capnet.device
                    with torch.set_grad_enabled(optimizer is not None):
                        prediction = capnet.points(points, feat)
                        loss = point_loss(prediction, *(torch.as_tensor(values,device=device) for values in (truth,offsets,bins)))
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"Nonfinite CAP-Net loss in {episode.table} frame {frame}")
                        if optimizer is not None:
                            (loss/args.batch).backward()
                    losses.append(float(loss.detach()))
                    if optimizer is not None and len(losses) % args.batch == 0:
                        optimizer.step()
                        optimizer.zero_grad()
                    if optimizer is None:
                        metrics.extend(metric_rows(prediction, truth, poses, world, rng))
                    if len(losses) >= budget:
                        break
                if len(losses) >= budget:
                    break
        finally:
            rig.close()
        if len(losses) >= budget:
            break
    if not losses:
        raise ValueError("No visible annotated microwave parts at the configured camera resolution")
    if optimizer is not None and len(losses) % args.batch:
        optimizer.step()
    result = dict(loss=float(np.mean(losses)), observations=len(losses))
    if optimizer is None:
        for cat in (DOOR, BUTTON):
            rows = [row for row in metrics if row["category"] == cat]
            matched = [row for row in rows if row["matched"]]
            result[str(cat)] = dict(evaluated=len(rows), matched=len(matched),
                                    accuracy_5deg_5cm=sum(row["passes_5deg_5cm"] for row in rows)/len(rows) if rows else None,
                                    rotation_deg=float(np.mean([row["rotation_deg"] for row in matched])) if matched else None,
                                    translation_cm=float(np.mean([row["translation_cm"] for row in matched])) if matched else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "weights", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--roi", type=int, default=644)
    parser.add_argument("--points", type=int, default=24576)
    parser.add_argument("--train-frames", type=int, default=20000)
    parser.add_argument("--val-frames", type=int, default=2000)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--warmup-epochs",type=int,default=5)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--evaluate-only",action="store_true",help="Evaluate the checkpoint on the held-out target split")
    args = parser.parse_args()
    if min(args.epochs,args.batch,args.train_frames,args.val_frames,args.stride,args.size)<1 or args.warmup_epochs<0:
        parser.error("Training sizes and budgets must be positive")
    if args.evaluate_only:
        if not json.loads((args.raw/"source.json").read_text())["path"].startswith("target/"):
            parser.error("Held-out evaluation requires the official target split")
        tables=sorted((args.raw/"data").rglob("*.parquet"))
        if not tables:
            raise FileNotFoundError(f"No target demonstrations in {args.raw}")
        capnet=CAPNet(args.weights,roi_size=args.roi,point_count=args.points,device=args.device)
        report=run_frames(args,capnet,tables,np.random.default_rng(args.seed),args.val_frames)
        args.out.mkdir(parents=True,exist_ok=True)
        (args.out/"target_metrics.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report),flush=True)
    else:
        fine_tune(args)


if __name__ == "__main__":
    main()
