"""Portable episode shards contain aligned geometry, language, field labels and native actions."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from .contracts import HORIZON, FIELD_NAMES, POINT_COUNT, SKILLS, compile_call
from .network import REF_WIDTH, ROLES


def atomic_torch(payload,path):
    tmp=path.with_suffix(path.suffix+".tmp")
    torch.save(payload,tmp)
    tmp.replace(path)


def pack_frame(snapshot,inv,world_labels,actions,valid,reference=None):
    keys=list(snapshot.parts)
    xyz,poses,kinds=snapshot.geometry()
    binding=np.array([keys.index(inv.bindings[r]) if r in inv.bindings else -1 for r in ROLES],np.int64)
    fields=np.zeros((len(FIELD_NAMES),3),np.float32)
    for name,role in inv.spec.requests:
        value=np.asarray(world_labels[name],dtype=np.float32)
        if name=="coordinate":
            local=value.reshape(1)
        else:
            object_from_world=np.linalg.inv(snapshot.parts[inv.bindings[role]].world_from_part)
            local=object_from_world[:3,:3]@value
            if name!="axis":
                local+=object_from_world[:3,3]
        fields[FIELD_NAMES.index(name),:len(local)]=local
    return dict(points=xyz,poses=poses,kinds=kinds,bindings=binding,fields=fields,
                history=snapshot.proprio,action=np.asarray(actions,np.float32),action_mask=np.asarray(valid,bool),
                rgb=np.stack([np.asarray(im) for im in snapshot.images]),summary=snapshot.summary,
                ids=np.asarray(keys,dtype="<U64"),
                part_sources=np.asarray([p.source for p in snapshot.parts.values()],dtype="<U32"),
                targets=np.array([inv.target,inv.tolerance],np.float32),
                reference=np.zeros((HORIZON,REF_WIDTH),np.float32) if reference is None else np.asarray(reference,np.float32),
                reference_known=np.asarray(reference is not None))


def write_episode(path,rows,*,skill,layout,instruction,space,source,progress=(),label_source=None,reference_source=None,
                  field_convention=None):
    if not rows:
        raise ValueError("Episode contains no valid training windows")
    n=max(len(r["kinds"]) for r in rows)
    keys=("points","poses","kinds","ids","part_sources")
    count=np.array([len(r["kinds"]) for r in rows])
    packed={k:np.stack([np.pad(r[k],[(0,n-len(r[k]))]+[(0,0)]*(r[k].ndim-1)) for r in rows]) for k in keys}
    packed.update({k:np.stack([r[k] for r in rows]) for k in rows[0] if k not in keys})
    packed["visible"]=np.arange(n)[None]<count[:,None]
    meta=dict(skill=skill,layout=layout,instruction=instruction,action_space=space,source=source,
              progress=list(progress),label_source=label_source)
    if reference_source is not None:
        meta["reference_source"]=reference_source
    if field_convention is not None:
        meta["field_convention"]=field_convention
    packed["meta"]=json.dumps(meta)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp.npz")
    np.savez_compressed(temp,**packed)
    temp.replace(path)


def load_episode(path):
    with np.load(path,allow_pickle=False) as item:
        e={k:item[k] for k in item.files}
    e["meta"]=json.loads(str(e["meta"]))
    n,k=e["kinds"].shape
    dims={"points":(n,k,POINT_COUNT,3),"poses":(n,k,4,4),"visible":(n,k),
          "fields":(n,len(FIELD_NAMES),3),"history":(n,8,16),
          "action":(n,HORIZON,12),"action_mask":(n,HORIZON),"targets":(n,2),"bindings":(n,3)}
    for name,shape in dims.items():
        if e[name].shape!=shape or not np.isfinite(e[name]).all():
            raise ValueError(f"{path}: invalid {name}; expected {shape}")
    e.setdefault("reference",np.zeros((n,HORIZON,REF_WIDTH),np.float32))
    e.setdefault("reference_known",np.zeros(n,bool))
    if e["reference"].shape!=(n,HORIZON,REF_WIDTH) or e["reference_known"].shape!=(n,) or not np.isfinite(e["reference"]).all():
        raise ValueError(f"{path}: invalid reference supervision")
    return e


def feature_episode(path,episode,backbone):
    meta=episode["meta"]
    images=[tuple(Image.fromarray(im) for im in frame) for frame in episode["rgb"]]
    def bindings(row):
        return {role:str(episode["ids"][row,episode["bindings"][row,ROLES.index(role)]])
                for role,_ in SKILLS[meta["skill"]].roles}
    # Candidate IDs used in the text are exactly the local candidate slot IDs.
    from .contracts import KINDS
    def info(row):
        return {str(episode["ids"][row,i]):KINDS[int(k)] for i,k in enumerate(episode["kinds"][row]) if episode["visible"][row,i]}
    def summary(row):
        return ", ".join(f"{uid}={kind}" for uid,kind in info(row).items())
    inv=compile_call(meta["skill"],bindings(0),info(0),target=episode["targets"][0,0],tolerance=episode["targets"][0,1])
    progress=meta.get("progress",())
    cache=backbone.encode(meta["instruction"],images[0],summary(0),progress,inv).tokens.to(device="cpu",dtype=torch.float16)
    pooled=torch.stack([backbone.encode(meta["instruction"],img,summary(i),progress).summary.cpu()
                        for i,img in enumerate(images)])
    tensors={k:torch.from_numpy(episode[k]) for k in Samples.keys}
    return dict(i1=pooled,i4=cache,width=backbone.width,**tensors,source=str(path.resolve()),size=path.stat().st_size,
                mtime=path.stat().st_mtime_ns)


class Samples(Dataset):
    keys=("points","poses","kinds","visible","fields","history","action","action_mask","targets","bindings",
          "reference","reference_known")
    def __init__(self,records,cache):
        self.records=records
        self.features=cache
        self.indices=[]
        self.groups={}
        for j,(path,meta,n) in enumerate(records):
            group=self.groups.setdefault(meta["skill"],[])
            for i in range(n):
                group.append(len(self.indices))
                self.indices.append((j,i))
        self.packets={}

    def __len__(self):
        return len(self.indices)

    def __getitem__(self,index):
        j,i=self.indices[index]
        path,meta,_=self.records[j]
        if j not in self.packets:
            self.packets[j]=torch.load(self.features[path],weights_only=True,mmap=True)
        packet=self.packets[j]
        fields={k:packet[k][i] for k in self.keys if k in packet}
        fields.setdefault("reference",torch.zeros(HORIZON,REF_WIDTH))
        fields.setdefault("reference_known",torch.tensor(False))
        scripted=meta.get("reference_source")=="commanded_osc" or meta.get("label_source")=="scripted_osc"
        fields["scripted_osc"]=torch.tensor(scripted)
        return fields|{"i1":packet["i1"][i],"i4":packet["i4"],"skill":meta["skill"]}


def batches(data,batch_size,generator):
    groups=[]
    for ids in data.groups.values():
        ordered=torch.tensor(ids)[torch.randperm(len(ids),generator=generator)]
        groups.extend(ordered.split(batch_size))
    return [groups[j] for j in torch.randperm(len(groups),generator=generator)]


def collate(rows,device):
    n=max(len(r["kinds"]) for r in rows)
    length=max(len(r["i4"]) for r in rows)
    def pad(t,shape):
        dest=t.new_zeros(shape)
        dest[:len(t)]=t
        return dest
    out={k:torch.stack([r[k] for r in rows]) for k in ("i1","fields","history","action","action_mask","targets","bindings")}
    for key in ("reference","reference_known","scripted_osc"):
        if key in rows[0]:
            out[key]=torch.stack([r[key] for r in rows])
    for k in ("points","poses","kinds","visible"):
        out[k]=torch.stack([pad(r[k],(n,*r[k].shape[1:])) for r in rows])
    out["i4"]=torch.stack([pad(r["i4"],(length,r["i4"].shape[-1])) for r in rows]).float()
    out["i4_mask"]=torch.arange(length)[None]>=torch.tensor([len(r["i4"]) for r in rows])[:,None]
    return {k:v.to(device) for k,v in out.items()},rows[0]["skill"]
