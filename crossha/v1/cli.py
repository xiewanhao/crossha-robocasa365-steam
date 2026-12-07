"""Download, prepare, train and run the V1 RoboCasa365 pipeline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import shutil
import torch
from .contracts import SKILLS, STEAM_SEQUENCE, TASKS
from .network import Backbone, Network
from .observation import Perception
from .runtime import Policy, checkpoint_has_trained_repair
from .train import read_records
from .steam_data import split_for

REPO="nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos"
REV="522e4ffa3bb9d9729f79b241c65fc9e589f2659c"
ROOT=Path(__file__).resolve().parents[2]


def fetch(args):
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.hf_api import RepoFile, RepoFolder
    api=HfApi()
    for task in args.tasks:
        path=f"pretrain/atomic/{task}"
        dates=sorted(row.path for row in api.list_repo_tree(REPO,repo_type="dataset",revision=REV,path_in_repo=path)
                     if isinstance(row,RepoFolder))
        if not dates:
            raise FileNotFoundError(f"No official dataset for {task}")
        full=dates[-1]+"/lerobot"
        tree=[row.path for row in api.list_repo_tree(REPO,repo_type="dataset",revision=REV,path_in_repo=full,recursive=True)
              if isinstance(row,RepoFile)]
        demos=sorted(x for x in tree if x.endswith(".parquet"))
        if args.episodes:
            demos=demos[:args.episodes]
        files=[]
        available=set(tree)
        for table in demos:
            name=Path(table).stem
            expected=[f"{full}/extras/{name}/{n}" for n in ("states.npz","model.xml.gz","ep_meta.json")]
            if not set(expected)<=available:
                raise ValueError(f"Demonstration {name} lacks replay data")
            files.extend([table,*expected])
        files.extend(p for p in tree if p.endswith(("/modality.json","/info.json","/dataset_meta.json")))
        def save(key):
            rel=Path(key).relative_to(full)
            destination=args.raw/task/rel
            if destination.is_file():
                return
            source=Path(hf_hub_download(REPO,key,repo_type="dataset",revision=REV))
            destination.parent.mkdir(parents=True,exist_ok=True)
            temp=destination.with_suffix(destination.suffix+".tmp")
            shutil.copyfile(source,temp)
            temp.replace(destination)
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(save,files))
        manifest=dict(repo=REPO,revision=REV,source=full,demos=len(demos),files=len(files))
        (args.raw/task/"source.json").write_text(json.dumps(manifest,indent=2))
        print(task,manifest,flush=True)


def native_assets(args):
    if args.assets is not None:
        return args.assets.resolve()
    spec=importlib.util.find_spec("robocasa")
    if spec is None:
        raise ModuleNotFoundError("Install RoboCasa365 or supply its official asset directory with --assets")
    return Path(spec.origin).parent/"models"/"assets"


def perception(args):
    from ..articulation.capnet import CAPNet
    c4=CAPNet(weights=args.capnet_dir,video=not args.no_video,device=args.perception_device,
              roi_size=args.capnet_roi,point_count=args.capnet_points)
    button=None
    if getattr(args,"button_detector",None) is not None:
        from .steam_button import ButtonPixels
        button=ButtonPixels().load(args.button_detector)
    return Perception(c4,c4.sam.model if not args.no_video else None,button_detector=button)


def prepare(args):
    from .native import prepare_episode
    routes=[]
    for task in args.tasks:
        for table in sorted((args.raw/task/"data").rglob("*.parquet")):
            extras=args.raw/task/"extras"/table.stem
            layout=json.loads((extras/"ep_meta.json").read_text())["layout_id"]
            split=split_for(layout)
            out=args.out/split/f"{task}-{table.stem}.npz"
            routes.append((table,extras,task,out))
    if not routes:
        raise FileNotFoundError("No official episodes at --raw")
    source=native_assets(args)
    model=perception(args)
    pending=[]
    for table,extras,task,out in routes:
        if not out.exists():
            result=prepare_episode(table,extras,task,source,model,out,stride=args.stride,size=args.size,
                                   annotation_fallback=args.annotation_fallback)
            pending.append(result)
            print(out,result,flush=True)
    groups=read_records(args.out)
    expected={TASKS[t] for t in args.tasks}
    if any({m["skill"] for _,m,_ in rows}!=expected for rows in groups.values()):
        raise ValueError("The downloaded subset lacks layout-disjoint train and validation episodes for each requested skill")
    (args.out/"prepare-last.json").write_text(json.dumps(pending,indent=2))


def rollout(args):
    from robocasa.utils.env_utils import create_env
    from .native import RoboCasaBackend
    checkpoint=torch.load(args.checkpoint,weights_only=True,map_location="cpu")
    required=set(STEAM_SEQUENCE) if args.task=="SteamInMicrowave" else {TASKS[args.task]}
    if not required<=set(checkpoint["skills"]):
        raise ValueError(f"Missing trained skills: {sorted(required-set(checkpoint['skills']))}")
    if checkpoint["action_space"]!="robocasa_normalized":
        raise ValueError("RoboCasa requires a native normalized action checkpoint")
    source=args.backbone or Path(checkpoint["backbone"])
    backbone=Backbone(source,args.device)
    if backbone.width!=checkpoint["context_width"]:
        raise ValueError("Checkpoint and backbone context widths differ")
    net=Network(checkpoint["context_width"],checkpoint["width"],ca1=checkpoint["ca1"]).to(args.device)
    net.load_state_dict(checkpoint["model"])
    env=create_env(args.task,split=args.split,seed=args.seed)
    backend=RoboCasaBackend(env,args.task,args.size,oracle_status=args.oracle_status,sim_part_mask=args.sim_part_mask)
    try:
        policy=Policy(backbone,net,perception(args),checkpoint["action_space"],
                      repair_enabled=checkpoint_has_trained_repair(checkpoint,args.checkpoint))
        plan=STEAM_SEQUENCE if args.task=="SteamInMicrowave" else None
        if plan and args.target is not None:
            raise ValueError("Use the task's per-skill targets for a composite rollout")
        targets=(tuple(backend.joint_target(s) for s in plan) if plan
                 else (args.target,) if args.target is not None else None)
        report=policy.run(backend,args.instruction or backend.env_meta["lang"],plan=plan,targets=targets,
                          allowed=checkpoint["skills"] if plan is None else plan,max_blocks=args.max_blocks,
                          target_for=backend.joint_target if plan is None and args.target is None else None)
        report.update(task=args.task,seed=args.seed,official_success=backend.success,
                      termination_uses_oracle=args.oracle_status,oracle_part_fallback=args.sim_part_mask,proposal_masks="simulator_whole_instance")
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(report,indent=2))
        print(report["status"],report["official_success"],len(report["trace"]))
    finally:
        backend.close()


def common(p):
    p.add_argument("--capnet-dir",type=Path,default=ROOT/"runs/capnet_models")
    p.add_argument("--size",type=int,default=224)
    p.add_argument("--no-video",action="store_true")
    p.add_argument("--perception-device",default="cpu")
    p.add_argument("--capnet-roi",type=int,default=224)
    p.add_argument("--capnet-points",type=int,default=4096)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    raw=sub.add_parser("fetch")
    raw.add_argument("--raw",type=Path,required=True)
    raw.add_argument("--tasks",choices=TASKS,nargs="+",default=tuple(TASKS))
    raw.add_argument("--episodes",type=int,default=0)
    raw.add_argument("--workers",type=int,default=6)
    raw.set_defaults(handler=fetch)
    prep=sub.add_parser("prepare")
    prep.add_argument("--raw",type=Path,required=True)
    prep.add_argument("--out",type=Path,required=True)
    prep.add_argument("--assets",type=Path)
    prep.add_argument("--stride",type=int,default=8)
    prep.add_argument("--annotation-fallback",action="store_true",help="Use labeled visible points only for training-window targets missed by CAP-Net")
    prep.add_argument("--tasks",choices=TASKS,nargs="+",default=tuple(TASKS))
    common(prep)
    prep.set_defaults(handler=prepare)
    test=sub.add_parser("rollout")
    test.add_argument("--task",choices=(*TASKS,"SteamInMicrowave"),required=True)
    test.add_argument("--checkpoint",type=Path,required=True)
    test.add_argument("--out",type=Path,required=True)
    test.add_argument("--backbone",type=Path)
    test.add_argument("--device",default="cuda")
    test.add_argument("--max-blocks",type=int,default=24)
    test.add_argument("--seed",type=int,default=0)
    test.add_argument("--split",choices=("target","pretrain"),default="target")
    test.add_argument("--instruction",help="Override the benchmark instruction for a research rollout")
    test.add_argument("--target",type=float,help="Atomic contract target in radians for a door or metres for a drawer")
    test.add_argument("--oracle-status",action="store_true")
    test.add_argument("--sim-part-mask",action="store_true",help="Diagnostic fallback to simulator part masks after CAP-Net misses")
    common(test)
    test.set_defaults(handler=rollout)
    args=parser.parse_args()
    torch.set_num_threads(1)
    args.handler(args)

if __name__=="__main__":main()
