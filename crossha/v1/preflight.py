"""Check the actual first-version IO and the local files required for native server training."""
import argparse
from pathlib import Path
import torch
import numpy as np
from .contracts import HORIZON, FIELD_NAMES, KINDS, SKILLS, POINT_COUNT
from .network import Network, ROLES
from .native import raw_action_order
from .runtime import PendingRepair, decode_actions, validate_actions
from .train import loss_for, trainable, STAGES


def exercise():
    torch.set_num_threads(1)
    net=Network(64,32)
    for skill,spec in SKILLS.items():
        num=3
        kinds=torch.zeros(2,num,dtype=torch.long)
        bindings=torch.full((2,len(ROLES)),-1,dtype=torch.long)
        for i,(role,kind) in enumerate(spec.roles):
            kinds[:,i]=KINDS.index(kind)
            bindings[:,ROLES.index(role)]=i
        poses=torch.eye(4).repeat(2,num,1,1)
        observation=torch.zeros(2,8,16)
        truth=torch.rand(2,len(FIELD_NAMES),3)*.045
        truth[:,FIELD_NAMES.index("axis")]=torch.tensor([0.,0.,1.])
        b=dict(points=torch.randn(2,num,POINT_COUNT,3)*.12,poses=poses,kinds=kinds,
               visible=torch.ones(2,num,dtype=torch.bool),fields=truth,history=observation,
               action=torch.zeros(2,HORIZON,12),action_mask=torch.ones(2,HORIZON,dtype=torch.bool),
               bindings=bindings,targets=torch.tensor([[spec.target,spec.tolerance]]*2),
               i1=torch.randn(2,64),i4=torch.randn(2,5,64),i4_mask=torch.zeros(2,5,dtype=torch.bool))
        for stage in STAGES:
            if stage=="repair" and not spec.repair_limit:
                continue
            to_update=trainable(net,stage)
            expected=set(map(id,to_update))
            net.zero_grad(set_to_none=True)
            loss=loss_for(net,stage,b,skill,"robocasa_normalized")
            assert torch.isfinite(loss)
            loss.backward()
            assert any(p.grad is not None and p.grad.abs().sum()>0 for p in to_update)
            assert all(p.grad is None for p in net.parameters() if id(p) not in expected)
        for mode in ("robocasa_normalized","panda_cartesian_m"):
            action=decode_actions(torch.randn(HORIZON,12),mode).numpy()
            validate_actions(action,mode)
    pending=PendingRepair(.6,.45,.12,-.10)
    assert pending.verified(.34) and not pending.verified(.62) and not pending.verified(None)
    test=np.arange(12)
    np.testing.assert_array_equal(raw_action_order(test),[5,6,7,8,9,10,11,0,1,2,3,4])
    print("Validated every skill's four applicable stage paths and both action conventions")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--backbone",type=Path)
    cli.add_argument("--capnet-dir",type=Path)
    cli.add_argument("--native",action="store_true")
    args=cli.parse_args()
    exercise()
    if args.backbone:
        if not (args.backbone/"config.json").is_file() or not list(args.backbone.glob("*.safetensors")):
            raise FileNotFoundError("Authorized model weights and config are required")
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA device for the server training profile")
    if args.capnet_dir:
        for name in ("ckpt.pth","sam2.1_hiera_large.pt"):
            file=args.capnet_dir/name
            if not file.is_file() or file.stat().st_size<10000000:
                raise FileNotFoundError(f"Missing or truncated model: {file}")
    if args.native:
        import robocasa
        asset=Path(robocasa.__file__).parent/"models/assets"
        for part in ("fixtures/microwaves","objects/objaverse","textures/flat"):
            if not (asset/part).is_dir():
                raise FileNotFoundError(f"Run the official kitchen asset setup; missing {asset/part}")
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA device for the server training profile")

if __name__=="__main__":main()
