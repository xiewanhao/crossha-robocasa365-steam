"""Small local training and native physics wiring check with recorded CAP-Net point clouds."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from ..articulation.ablate import DEFAULT_QWEN, OUT, ROOT
from ..articulation.capnet import CAPNet
from ..articulation.plant import PandaMicrowave
from .contracts import HORIZON, compile_call
from .data import pack_frame, write_episode
from .network import Backbone, Network
from .observation import Camera, Observation, Perception, Snapshot, TrackedPart
from .runtime import Policy, checkpoint_has_trained_repair
from .train import run


class PlantBackend:
    action_space="panda_cartesian_m"

    def __init__(self,model):
        self.plant=PandaMicrowave(model,40)
        self.tick=0

    def proprio(self):
        proprio=np.zeros(16,np.float32)
        proprio[6]=proprio[13]=1
        proprio[7:10]=self.plant.d.site_xpos[self.plant.tcp]
        return proprio

    def observe(self):
        rgb,depth,k,pose,mask=self.plant.camera()
        cameras=(Camera("eye",rgb,depth,k,pose,{"microwave":mask}),)
        obs=Observation(self.tick,cameras,np.eye(4),self.proprio(),{"microwave":"door"},calibrated_frames={"microwave":np.eye(4)})
        self.tick+=1
        return obs

    def execute(self,action):
        self.plant.execute(action)


def prepare(out):
    source=OUT/"next"/"capnet_fields"
    fixtures=ROOT/"runs"/"fixture_assets"/"fixtures"/"microwaves"
    for split,assets in (("train",(50,72,78)),("val",(53,))):
        for asset in assets:
            rows=[]
            for angle in (15,30,45,60):
                with np.load(source/f"{asset:03}-{angle:02}.npz") as data:
                    points=data["points"]
                    if len(points)<100:
                        continue
                    labels=data["target"]
                backend=PlantBackend(fixtures/f"Microwave{asset:03}")
                try:
                    backend.plant.d.qpos[backend.plant.door]=-np.deg2rad(angle)
                    import mujoco
                    mujoco.mj_forward(backend.plant.m,backend.plant.d)
                    rgb=backend.observe().cameras[0].rgb
                    prop=backend.proprio()
                    frame=np.eye(4)
                    frame[:3,3]=np.median(points,axis=0)
                    part=TrackedPart("part-1","microwave","door",points,frame,0,"capnet_recorded")
                    snap=Snapshot(0,(Image.fromarray(rgb),),{part.uid:part},np.repeat(prop[None],8,axis=0),np.eye(4),{},frozenset())
                    inv=compile_call("close_door",{"part":part.uid},{part.uid:"door"})
                    pivot=np.r_[labels[1:3],np.median(points[:,2])]
                    radii=np.linalg.norm(points[:,:2]-pivot[:2],axis=1)
                    patch=np.median(points[radii>np.quantile(radii,.70)],axis=0)
                    tangent=np.cross(-labels[3:],patch-pivot)
                    target=patch-.058*tangent/max(np.linalg.norm(tangent),1e-6)
                    delta=target-prop[7:10]
                    action=np.zeros((HORIZON,12),np.float32)
                    action[:,5:8]=delta/max(np.linalg.norm(delta),1e-6)*min(np.linalg.norm(delta)/16,.007)
                    rows.append(pack_frame(snap,inv,dict(coordinate=labels[0],pivot=pivot,axis=labels[3:],contact=patch),
                                           action,np.ones(HORIZON,bool)))
                finally:
                    backend.plant.close()
            write_episode(out/split/f"Microwave{asset:03}.npz",rows,skill="close_door",layout=f"fixture-{asset}",
                          instruction="Close the microwave door.",space=PlantBackend.action_space,source="CAP-Net recorded points + scripted actions")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    args.data=args.out/"data"
    args.width,args.device,args.seed,args.batch,args.lr,args.epochs,args.no_ca1=32,"cpu",11,4,.0015,[3,22,14,6],False
    args.backbone=DEFAULT_QWEN
    torch.set_num_threads(1)
    data=args.out
    args.out=data/"training"
    if not (args.out/"policy.pt").exists():
        if not any((args.data/"train").glob("*.npz")):
            prepare(args.data)
        run(args)
    checkpoint_path=args.out/"policy.pt"
    state=torch.load(checkpoint_path,weights_only=True)
    model=Network(state["context_width"],state["width"],ca1=state["ca1"])
    model.load_state_dict(state["model"])
    backbone=Backbone(args.backbone,"cpu")
    perception=Perception(CAPNet())
    backend=PlantBackend(ROOT/"runs"/"fixture_assets"/"fixtures"/"microwaves"/"Microwave064")
    try:
        report=Policy(backbone,model,perception,state["action_space"],
                      repair_enabled=checkpoint_has_trained_repair(state,checkpoint_path)).run(
            backend,"Close the microwave door.",allowed=state["skills"],max_blocks=2)
        report.update(action_space=state["action_space"],physics_seconds=backend.plant.d.time,
                      final_hinge_deg=float(-np.rad2deg(backend.plant.d.qpos[backend.plant.door])),
                      checkpoint=str(args.out/"policy.pt"))
        assert report["trace"] and report["trace"][0]["action_shape"]==[16,12]
        assert abs(backend.plant.d.time-.8*len(report["trace"]))<.001
        (data/"rollout.json").write_text(json.dumps(report,indent=2))
        print("Verified checkpoint reload and physical I1–I6 path", report["status"],len(report["trace"]))
    finally:
        backend.plant.close()

if __name__=="__main__":main()
