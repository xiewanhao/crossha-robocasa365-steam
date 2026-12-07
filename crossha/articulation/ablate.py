"""Conditional hinge-field experiment on disjoint RoboCasa microwave assets."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from ..backbone import FrozenPolicy, encode_turn
from .attention import FieldHead, VARIANTS

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent.parent / "小脑相关动作修复/输出/CrossHA第一版组件调研/组件8_SAGE迁移/diagnostic_data"
DEFAULT_QWEN = ROOT / "runs/wiring/tiny-fixture-qwen"
OUT = ROOT / "runs/c8_hinge"
SKILL = "Selected skill: close the microwave door. Bound role: hinge door."


@torch.inference_mode()
def context(policy, rgb):
    batch = encode_turn(policy.processor, SKILL, Image.fromarray(rgb), [], policy.prefix).to(policy.model.device)
    states = policy.model(**batch, output_hidden_states=True, use_cache=False).hidden_states
    is_image = batch.input_ids[0] == policy.model.config.image_token_id
    # Keep both the image regions and the final selected-skill context token.
    return torch.cat((states[-2][0, is_image], states[-1][0, -1:]), 0).cpu().float()


def load_splits(data, policy):
    splits = []
    for name in ("hinges", "hinge_axis_validation", "hinges_heldout_geometry"):
        with np.load(data / (name + ".npz")) as d:
            points = torch.from_numpy(d["points"][:, ::4].copy())
            rgb = d["rgb"]
            contexts = torch.stack([context(policy, im) for im in rgb])
            target = torch.from_numpy(np.column_stack((d["angle"], d["pivot"][:, :2], d["axis"]))).float()
            splits.append((points, contexts, target, d["asset"]))
    assets = [set(s[-1]) for s in splits]
    assert all(assets[i].isdisjoint(assets[j]) for i,j in ((0,1),(0,2),(1,2)))
    return splits


def loss(y, t):
    return (F.smooth_l1_loss(y["angle"], t[:,0]) +
            F.smooth_l1_loss(y["axis_xy_point"] * 4, t[:,1:3] * 4) +
            (1 - (y["axis"] * t[:,3:]).sum(-1)).mean())


def metrics(y, t):
    return {"angle_deg": float(torch.rad2deg((y["angle"] - t[:,0]).abs()).mean()),
            "axis_position_cm": float((y["axis_xy_point"] - t[:,1:3]).norm(dim=1).mean()*100),
            "axis_direction_deg": float(torch.rad2deg(torch.acos((y["axis"] * t[:,3:]).sum(-1).clamp(-1,1))).mean())}


def train(splits, variant, seed, epochs, out, backbone):
    train_set, validation, test = splits
    x, c, t, _ = train_set
    torch.manual_seed(seed)
    model = FieldHead(c.shape[-1], variant)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015)
    order = torch.Generator().manual_seed(seed + 40)
    best, best_epoch, state = float("inf"), 0, None
    for epoch in range(epochs):
        model.train()
        for ids in torch.randperm(len(t), generator=order).split(32):
            optimizer.zero_grad()
            loss(model(x[ids], c[ids]), t[ids]).backward()
            optimizer.step()
        with torch.no_grad():
            model.eval()
            score = loss(model(*validation[:2]), validation[2]).item()
            if score < best:
                best, best_epoch = score, epoch+1
                state = {k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state)
    if variant == "full":
        torch.save({"state":state,"context_width":c.shape[-1], "backbone": str(backbone.resolve())}, out/f"full-{seed}.pt")
    with torch.no_grad():
        y = model(*test[:2])
        by_asset = {}
        for asset in np.unique(test[3]):
            idx = np.flatnonzero(test[3] == asset)
            by_asset[str(asset)] = metrics({k:v[idx] for k,v in y.items()}, test[2][idx])
    return {"variant":variant, "seed":seed, "best_epoch":best_epoch, **metrics(y,test[2]), "assets":by_asset}


def run(args):
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    policy = FrozenPolicy.load(args.backbone, "Estimate fields requested by the active skill.")
    splits = load_splits(args.data, policy)
    t = splits[0][2].mean(0)
    prior = {"angle":t[0].expand(len(splits[2][2])),
             "axis_xy_point":t[1:3].expand(len(splits[2][2]),-1),
             "axis":F.normalize(t[3:],dim=0).expand(len(splits[2][2]),-1)}
    results = {"backbone":str(args.backbone), "sampling":"every fourth point in recorded bound cloud",
               "splits":[dict(frames=len(s[2]),assets=np.unique(s[3]).tolist()) for s in splits],
               "train_mean_baseline":metrics(prior,splits[2][2]), "runs":[]}
    for seed in args.seeds:
        for variant in VARIANTS:
            row = train(splits, variant, seed, args.epochs, args.out, args.backbone)
            results["runs"].append(row)
            tmp = args.out/"metrics.tmp"
            tmp.write_text(json.dumps(results,indent=2))
            tmp.replace(args.out/"metrics.json")
            print(variant, seed, row['angle_deg'], row['axis_position_cm'], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=DATA)
    cli.add_argument("--backbone",type=Path,default=DEFAULT_QWEN)
    cli.add_argument("--out",type=Path,default=OUT)
    cli.add_argument("--epochs",type=int,default=55)
    cli.add_argument("--seeds",type=int,nargs="+",default=[11,29,47])
    run(cli.parse_args())
