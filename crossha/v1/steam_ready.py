"""Check the on-disk inputs for an executable SteamInMicrowave training stage."""

import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path

from .assets import source_members
from .steam_data import split_for


def split_ready(source, assets):
    tables=sorted((source/"data").rglob("*.parquet"))
    episodes=[]
    missing=[]
    layouts=defaultdict(set)
    for table in tables:
        extra=source/"extras"/table.stem
        for name in ("states.npz","model.xml.gz","ep_meta.json"):
            if not (extra/name).is_file():
                missing.append(str(extra/name))
        if (extra/"ep_meta.json").is_file():
            layout=json.loads((extra/"ep_meta.json").read_text())["layout_id"]
            split=split_for(layout)
            layouts[split].add(layout)
            episodes.append(split)
    needed=source_members(source)
    absent=sorted(p for p in needed if not (assets/p).is_file())
    return dict(episodes=len(tables),groups=dict(Counter(episodes)),layouts={k:sorted(v) for k,v in layouts.items()},
                missing_episode_files=len(missing),assets=len(needed),missing_assets=len(absent),
                missing_asset_examples=absent[:5])


def check(args):
    work=args.work
    source=work/"raw/pretrain"
    if args.assets is None:
        spec=importlib.util.find_spec("robocasa")
        if spec is None:
            raise ModuleNotFoundError("Install the pinned RoboCasa source or supply --assets")
        args.assets=Path(spec.origin).parent/"models/assets"
    data=split_ready(source,args.assets)
    issues=[]
    if not data["groups"].get("train") or not data["groups"].get("val"):
        issues.append("missing layout-disjoint pretrain training or validation episodes")
    if data["missing_episode_files"] or data["missing_assets"]:
        issues.append("pretrain episode or kitchen asset files are incomplete")
    missing_weights=[name for name in ("sam2.1_hiera_large.pt","ckpt.pth")
                     if not (args.weights/name).is_file() or (args.weights/name).stat().st_size<10_000_000]
    if missing_weights:
        issues.append("missing perception checkpoints")
    experts=Counter()
    if args.stage=="heads":
        if not (work/"capnet/ckpt.pth").is_file():
            issues.append("CAP-Net fine-tune checkpoint is missing")
        for manifest in (work/"expert_raw").glob("*/source.json"):
            item=json.loads(manifest.read_text())
            if item["split"]=="pretrain":
                experts.update(call["skill"] for call in item["calls"] if not call["error"] and call["stop"]>call["start"])
        if sum(experts.values())<1000 or len(experts)<3:
            issues.append("fewer than 1,000 successful pretrain expert calls or incomplete skill coverage")
        if args.backbone is None or not (args.backbone/"config.json").is_file():
            issues.append("frozen backbone configuration is missing")
        else:
            index=args.backbone/"model.safetensors.index.json"
            if index.is_file():
                names=set(json.loads(index.read_text())["weight_map"].values())
            else:
                names={"model.safetensors"}
            if any(not (args.backbone/name).is_file() for name in names):
                issues.append("frozen backbone has incomplete weight shards")
    report=dict(stage=args.stage,ready=not issues,data=data,missing_weights=missing_weights,
                successful_expert_calls=dict(experts),issues=issues)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,default=Path("runs/steam"))
    parser.add_argument("--weights",type=Path,default=Path("runs/capnet_models"))
    parser.add_argument("--assets",type=Path)
    parser.add_argument("--backbone",type=Path)
    parser.add_argument("--stage",choices=("capnet","heads"),required=True)
    args=parser.parse_args()
    report=check(args)
    print(json.dumps(report,indent=2),flush=True)
    raise SystemExit(0 if report["ready"] else 1)


if __name__=="__main__":
    main()
