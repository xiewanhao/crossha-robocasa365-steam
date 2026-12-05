"""Evaluate V1 field errors and isolated skill/binding predictions on target shards."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch

from .contracts import FIELD_NAMES, FIELD_WIDTH, KINDS, SKILLS
from .data import Samples, atomic_torch, batches, collate, feature_episode, load_episode
from .network import Backbone, Network, ROLES, SKILL_NAMES


TARGET_SKILLS=("place_in_microwave","close_door","press_start")


@torch.inference_mode()
def measure(args):
    checkpoint=torch.load(args.checkpoint,weights_only=True,map_location="cpu")
    allowed=[SKILL_NAMES.index(name) for name in TARGET_SKILLS if name in checkpoint["skills"]]
    if not allowed:
        raise ValueError("Checkpoint contains no SteamInMicrowave skills")
    backbone_path=args.backbone or Path(checkpoint["backbone"])
    records=[]
    cache={}
    args.cache.mkdir(parents=True,exist_ok=True)
    backbone=None
    for path in sorted((args.data/"test").glob("*.npz")):
        episode=load_episode(path)
        records.append((path,episode["meta"],len(episode["points"])))
        source=f"{path.resolve()}:{path.stat().st_mtime_ns}:{backbone_path.resolve()}"
        key=hashlib.sha256(source.encode()).hexdigest()[:24]
        handle=args.cache/(key+".pt")
        if not handle.exists():
            backbone=backbone or Backbone(backbone_path,args.device)
            if backbone.width!=checkpoint["context_width"]:
                raise ValueError("Checkpoint and frozen backbone dimensions differ")
            atomic_torch(feature_episode(path,episode,backbone),handle)
        cache[path]=handle
    if not records:
        raise ValueError("No target test shards are available")
    del backbone
    model=Network(checkpoint["context_width"],checkpoint["width"],ca1=checkpoint["ca1"]).to(args.device).eval()
    model.load_state_dict(checkpoint["model"])
    source=Samples(records,cache)
    scores=defaultdict(list)
    fields=defaultdict(list)
    for indices in batches(source,args.batch,torch.Generator().manual_seed(17)):
        b,skill=collate([source[i] for i in indices],args.device)
        n=len(indices)
        spec=SKILLS[skill]
        skill_index=torch.full((n,),SKILL_NAMES.index(skill),dtype=torch.long,device=args.device)
        logits,pointers=model.select(b["i1"],b["points"],b["poses"],b["kinds"],b["history"],skill_index)
        predicted=torch.tensor(allowed,device=args.device)[logits[:,allowed].argmax(-1)]
        correct=predicted==skill_index
        binding_correct=torch.ones_like(correct)
        for role,kind in spec.roles:
            r=ROLES.index(role)
            permitted=(b["kinds"]==KINDS.index(kind))&b["visible"]
            selected=pointers[:,r].masked_fill(~permitted,-torch.inf).argmax(-1)
            binding_correct&=selected==b["bindings"][:,r]
        scores[skill].extend(zip(correct.cpu().tolist(),binding_correct.cpu().tolist()))
        tokens,body=model.encode_geometry(b["points"],b["poses"],b["kinds"],b["history"])
        prediction=model.fields(tokens,body,b["i4"],skill,b["bindings"],b["targets"]/spec.scale,i4_mask=b["i4_mask"])
        for field,(value,logvar) in prediction.items():
            truth=b["fields"][:,FIELD_NAMES.index(field),:FIELD_WIDTH[field]]
            if field=="axis":
                error=torch.rad2deg(torch.acos((value*truth).sum(-1).clamp(-1.,1.)))
            elif field=="coordinate" and skill=="close_door":
                error=torch.rad2deg((value-truth).abs().squeeze(-1))
            else:
                error=(value-truth).norm(dim=-1)*100.
            unit="deg" if field=="axis" or field=="coordinate" and skill=="close_door" else "cm"
            fields[(skill,field,unit)].extend(zip(error.cpu().tolist(),logvar.squeeze(-1).cpu().tolist()))
    report={"selector":{},"fields":[],"target_calls":len(records),"target_windows":len(source)}
    for skill,paired in scores.items():
        rows=np.asarray(paired,dtype=bool)
        report["selector"][skill]=dict(windows=len(rows),skill_accuracy=float(rows[:,0].mean()),
                                      binding_accuracy_with_true_skill=float(rows[:,1].mean()),
                                      joint_accuracy=float(rows.all(1).mean()))
    for (skill,field,unit),paired in fields.items():
        error,variance=np.asarray(paired).T
        statistic=spearmanr(variance,error).statistic if len(error)>2 and np.ptp(variance)>0 and np.ptp(error)>0 else np.nan
        report["fields"].append(dict(skill=skill,field=field,unit=unit,windows=len(error),mae=float(error.mean()),
                                     p95=float(np.percentile(error,95)),uncertainty_error_spearman=float(statistic) if np.isfinite(statistic) else None))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("data","checkpoint","cache","out"):
        parser.add_argument(f"--{key}",type=Path,required=True)
    parser.add_argument("--backbone",type=Path)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--batch",type=int,default=4)
    args=parser.parse_args()
    if args.batch<1:
        parser.error("Batch size must be positive")
    report=measure(args)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    temp=args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(report,indent=2))
    temp.replace(args.out)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
