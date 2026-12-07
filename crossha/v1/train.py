"""Staged teacher-forced training, validation, checkpointing and restart."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from .contracts import FIELD_NAMES, FIELD_WIDTH, KINDS, SKILLS
from .data import Samples, atomic_torch, batches, collate, feature_episode, load_episode
from .network import Backbone, Network, ROLES, SKILL_NAMES, reference_trajectory

STAGES={
    "selector":("selector_parts","selector_body","selector_skill","i1","role","binding","select_head"),
    "fields":("pen","body","i4","skill","queries","goal","bridge","readout"),
    "actions":("action","pen.read","pen.tcp"),
    "repair":("repair",),
}


def trainable(model,stage):
    for name,p in model.named_parameters():
        p.requires_grad_(any(name==prefix or name.startswith(prefix+".") for prefix in STAGES[stage]))
    return [p for p in model.parameters() if p.requires_grad]


def native_action_error(raw,label):
    continuous=[0,1,2,3,5,6,7,8,9,10]
    discrete=[4,11]
    motion=(raw[...,continuous].tanh()-label[...,continuous]).abs().mean(-1)
    commands=F.binary_cross_entropy_with_logits(raw[...,discrete],
                                               (label[...,discrete]>=.5).float(),reduction="none").mean(-1)
    return motion+commands


def loss_for(model,stage,b,skill,space):
    spec=SKILLS[skill]
    index=torch.full((len(b["points"]),),SKILL_NAMES.index(skill),dtype=torch.long,device=b["points"].device)
    if stage=="selector":
        logits,bindings=model.select(b["i1"],b["points"],b["poses"],b["kinds"],b["history"],index)
        loss=F.cross_entropy(logits,index)
        for role,kind in spec.roles:
            pos=ROLES.index(role)
            permitted=(b["kinds"]==KINDS.index(kind))&b["visible"]
            label=b["bindings"][:,pos]
            if torch.any(label<0) or not permitted.gather(1,label[:,None]).all():
                raise ValueError(f"Invalid binding labels for {skill}/{role}")
            loss+=F.cross_entropy(bindings[:,pos].masked_fill(~permitted,-1e4),label)
        return loss
    tokens,body=model.encode_geometry(b["points"],b["poses"],b["kinds"],b["history"])
    goal=b["targets"]/spec.scale
    estimate=model.fields(tokens,body,b["i4"],skill,b["bindings"],goal,i4_mask=b["i4_mask"])
    truth={name:b["fields"][:,FIELD_NAMES.index(name),:FIELD_WIDTH[name]] for name,_ in spec.requests}
    if stage=="fields":
        losses=[]
        for name,(value,logvar) in estimate.items():
            if name=="axis":
                error=1-(value*truth[name]).sum(-1,keepdim=True)
            else:
                diff=(value-truth[name])/(spec.scale if name=="coordinate" else .15)
                error=F.smooth_l1_loss(diff,torch.zeros_like(diff),reduction="none").mean(-1,keepdim=True)
            losses.append((error*torch.exp(-logvar) + .1*logvar).mean())
        return torch.stack(losses).mean()
    if stage=="repair":
        original,uncertainty=estimate["coordinate"]
        y=truth["coordinate"]
        corrupted=original.detach()+torch.linspace(-1.5,1.5,len(original),device=original.device).unsqueeze(-1)*spec.repair_limit
        delta,gain=model.correct(corrupted,y,uncertainty.detach(),skill)
        corrected=corrupted+delta
        gain_target=((corrupted-y).abs()-(corrected.detach()-y).abs()).clamp_min(0)
        return ((corrected-y).abs().mean()+.25*(gain-gain_target).abs().mean())/spec.repair_limit
    use_truth=(torch.arange(len(tokens),device=tokens.device)%2==0)[:,None]
    if space=="robocasa_normalized" and not model.training:
        use_truth=torch.zeros_like(use_truth)
    field={k:(torch.where(use_truth,truth[k],v[0].detach()),v[1]) for k,v in estimate.items()}
    ref,_=reference_trajectory(skill,b["targets"][:,0],field,b["poses"],b["bindings"],b["history"])
    if space=="panda_cartesian_m" and "reference_known" in b:
        ref=torch.where(b["reference_known"][:,None,None],b["reference"],ref)
    tcp=b["history"][:,-1,7:10]
    raw=model.actions(ref,body,tokens,b["bindings"],skill,tcp)
    label=b["action"]
    mask=b["action_mask"]
    if not mask.any():
        raise ValueError("An action training batch needs at least one valid step")
    if space=="panda_cartesian_m":
        return F.l1_loss(raw[:,:,5:8][mask],label[:,:,5:8][mask]/.007)
    error=native_action_error(raw[mask],label[mask])
    if not model.training:
        return error.mean()
    scripted=b.get("scripted_osc",torch.zeros(len(tokens),device=tokens.device,dtype=torch.bool))
    paired=b.get("reference_known",torch.zeros_like(scripted))
    plan_weight=torch.where(scripted,1.,.5)[:,None].expand_as(mask)
    if paired.any():
        teacher_ref=b["reference"][paired]
        position=(ref[paired,:,:3]-teacher_ref[:,:,:3]).norm(dim=-1)/.035
        rotation=(ref[paired,:,6:9]-teacher_ref[:,:,6:9]).norm(dim=-1)/.35
        # A demonstrated command is weaker supervision for a geometrically
        # different plan than for the exact reference it was paired with.
        agreement=(.10+.90*torch.exp(-position.square()-rotation.square()))
        plan_weight=plan_weight.clone()
        plan_weight[paired]*=agreement
    plan_weight=plan_weight[mask]
    total=(error*plan_weight).sum()
    weight=plan_weight.sum()
    if paired.any():
        teacher=model.actions(b["reference"][paired],body[paired],tokens[paired],b["bindings"][paired],skill,tcp[paired])
        teacher_mask=mask[paired]
        teacher_weight=torch.where(scripted[paired],2.,.5)[:,None].expand_as(teacher_mask)[teacher_mask]
        total=total+(native_action_error(teacher[teacher_mask],label[paired][teacher_mask])*teacher_weight).sum()
        weight=weight+teacher_weight.sum()
    return total/weight


def read_records(data, *, allow_partial=False):
    records={}
    for split in ("train","val"):
        rows=[]
        for path in sorted((data/split).glob("*.npz")):
            e=load_episode(path)
            rows.append((path,e["meta"],len(e["points"])))
        if not rows and not allow_partial:
            raise ValueError(f"No training shards at {data/split}")
        records[split]=rows
    if {m["layout"] for _,m,_ in records["train"]}&{m["layout"] for _,m,_ in records["val"]}:
        raise ValueError("Train and validation layouts overlap")
    if not allow_partial and {m["skill"] for _,m,_ in records["train"]}!={m["skill"] for _,m,_ in records["val"]}:
        raise ValueError("Every skill needs train and validation episodes")
    if not any(records.values()):
        raise ValueError(f"No train or validation shards at {data}")
    return records


def run(args):
    torch.manual_seed(args.seed)
    root=args.out.resolve()
    root.mkdir(parents=True,exist_ok=True)
    records=read_records(args.data)
    experts=read_records(args.expert_data,allow_partial=True) if getattr(args,"expert_data",None) is not None else None
    action_records=records
    if experts is not None:
        # Keep the same spatial split across the two independent data sources.
        action_records={split:experts[split]+records[split] for split in ("train","val")}
        if {m["layout"] for _,m,_ in action_records["train"]}&{m["layout"] for _,m,_ in action_records["val"]}:
            raise ValueError("Demonstration and scripted expert layout splits overlap")
        if {m["skill"] for _,m,_ in action_records["train"]}!={m["skill"] for _,m,_ in action_records["val"]}:
            raise ValueError("Combined action data must cover every skill in both splits")
    spaces={m["action_space"] for group in action_records.values() for _,m,_ in group}
    if len(spaces)!=1:
        raise ValueError("Train a separate action head for each executor")
    space=spaces.pop()
    source=args.backbone.resolve()
    meta_path=root/"run.json"
    order=("fields","actions","selector","repair") if getattr(args,"steam_order",False) else tuple(STAGES)
    meta=dict(backbone=str(source),width=args.width,ca1=not args.no_ca1,action_space=space,
              batch=args.batch,seed=args.seed,lr=args.lr,epochs=args.epochs,
              data={k:[(str(p.resolve()),p.stat().st_mtime_ns,p.stat().st_size) for p,_,_ in rows] for k,rows in records.items()})
    initial=None
    if getattr(args,"init_checkpoint",None) is not None:
        with args.init_checkpoint.open("rb") as handle:
            meta["init_checkpoint_sha256"]=hashlib.file_digest(handle,"sha256").hexdigest()
            handle.seek(0)
            initial=torch.load(handle,weights_only=True,map_location="cpu")
        expected=(str(source),args.width,not args.no_ca1,space)
        actual=tuple(initial[key] for key in ("backbone","width","ca1","action_space"))
        if expected!=actual:
            raise ValueError("The initial policy must use the same backbone, width, CA1 setting and action space")
    if space=="robocasa_normalized":
        meta["action_objective"]="matched_planned_and_paired"
        if args.epochs[tuple(STAGES).index("actions")]:
            meta["reference_sha256"]=hashlib.sha256(inspect.getsource(reference_trajectory).encode()).hexdigest()
    if getattr(args,"steam_order",False):
        meta["stage_order"]=list(order)
    if experts is not None:
        meta["expert_data"]={k:[(str(p.resolve()),p.stat().st_mtime_ns,p.stat().st_size) for p,_,_ in rows] for k,rows in experts.items()}
    meta=json.loads(json.dumps(meta))
    if meta_path.exists() and json.loads(meta_path.read_text())!=meta:
        raise ValueError("Run settings changed; use a separate output directory")
    meta_path.write_text(json.dumps(meta,indent=2))
    cache_dir=root/"features"
    cache_dir.mkdir(exist_ok=True)
    cache={}
    backbone=None
    for group in action_records.values():
        for path,_,_ in group:
            name=hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:20]+".pt"
            handle=cache_dir/name
            if not handle.exists():
                backbone=backbone or Backbone(source,args.device)
                atomic_torch(feature_episode(path,load_episode(path),backbone),handle)
            cache[path]=handle
    del backbone
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    width=torch.load(next(iter(cache.values())),weights_only=True)["width"]
    model=Network(width,args.width,ca1=not args.no_ca1).to(args.device)
    trained_stages=[]
    if initial is not None:
        if width!=initial["context_width"]:
            raise ValueError("The initial policy and features have different context widths")
        model.load_state_dict(initial["model"])
        trained_stages=list(initial.get("trained_stages",()))
    train,valid=(Samples(records[k],cache) for k in ("train","val"))
    action_train,action_valid=(Samples(action_records[k],cache) for k in ("train","val")) if experts is not None else (train,valid)
    epoch_count=dict(zip(STAGES,args.epochs))
    for stage in order:
        num_epochs=epoch_count[stage]
        checkpoint=root/f"{stage}.pt"
        if num_epochs==0 or (stage=="repair" and not any(SKILLS[k].repair_limit for k in train.groups)):
            continue
        if stage not in trained_stages:
            trained_stages.append(stage)
        last=root/f"{stage}.resume.pt"
        if checkpoint.exists():
            model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location=args.device)["model"])
            continue
        opt=torch.optim.AdamW(trainable(model,stage),lr=args.lr)
        start,best,best_weights,history=0,float("inf"),None,[]
        if last.exists():
            prior=torch.load(last,map_location=args.device,weights_only=True)
            model.load_state_dict(prior["model"])
            opt.load_state_dict(prior["optimizer"])
            start,best,best_weights,history=(prior[k] for k in ("epoch","best","best_weights","history"))
        for epoch in range(start,num_epochs):
            sums=[]
            stage_data=(action_train,action_valid) if stage=="actions" else (train,valid)
            for split,samples in zip(("train","val"),stage_data):
                model.train(split=="train")
                result=[]
                for ids in batches(samples,args.batch,torch.Generator().manual_seed(args.seed+epoch+(0 if split=="train" else 10000))):
                    packet,skill=collate([samples[i] for i in ids],args.device)
                    if stage=="repair" and not SKILLS[skill].repair_limit:
                        continue
                    with torch.set_grad_enabled(split=="train"):
                        loss=loss_for(model,stage,packet,skill,space)
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"{stage}: non-finite loss")
                        if split=="train":
                            opt.zero_grad()
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                            opt.step()
                    result.append(float(loss.detach()))
                sums.append(sum(result)/len(result))
            history.append(dict(epoch=epoch+1,train=sums[0],val=sums[1]))
            print(stage,history[-1],flush=True)
            if sums[1]<best:
                best=sums[1]
                best_weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            atomic_torch(dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch+1,
                              best=best,best_weights=best_weights,history=history),last)
        model.load_state_dict(best_weights)
        atomic_torch(dict(model=best_weights,history=history),checkpoint)
    atomic_torch(dict(model=model.state_dict(),context_width=width,width=args.width,ca1=not args.no_ca1,
                      action_space=space,skills=sorted(train.groups),backbone=str(source),
                      trained_stages=trained_stages),root/"policy.pt")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--backbone",type=Path,required=True)
    cli.add_argument("--expert-data",type=Path)
    cli.add_argument("--init-checkpoint",type=Path,help="Initialize the policy before fitting the requested heads")
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--epochs",type=int,nargs=4,default=[12,30,35,10],
                     metavar=("SELECTOR","FIELDS","ACTIONS","REPAIR"))
    cli.add_argument("--width",type=int,default=96)
    cli.add_argument("--batch",type=int,default=16)
    cli.add_argument("--lr",type=float,default=.0006)
    cli.add_argument("--seed",type=int,default=11)
    cli.add_argument("--no-ca1",action="store_true")
    cli.add_argument("--steam-order",action="store_true",help="Train fields, actions, selector, then optional repair")
    args=cli.parse_args()
    if args.width<4 or args.width%4 or args.batch<1 or any(n<0 for n in args.epochs):
        cli.error("Width must be a multiple of four; batch and epochs must be valid")
    torch.set_num_threads(2)
    run(args)

if __name__=="__main__":main()
