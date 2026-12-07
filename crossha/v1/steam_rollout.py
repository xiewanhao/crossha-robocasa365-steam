"""Run a trained selector and policy on both SteamInMicrowave protocols."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .cli import common, perception
from .contracts import compile_call
from .native import RoboCasaBackend
from .network import Backbone, Network
from .observation import Perception
from .runtime import Policy, checkpoint_has_trained_repair
from .steam_data import TASK, read_episode
from .steam_world import PandaOSC, SteamWorld, make_env, reset_pa
from scipy.spatial.transform import Rotation


ALLOWED = ("place_in_microwave", "close_door", "press_start")
SWITCHES=("select","bind","perception","fields","reference","action","termination")
STAGES={"S1":("select","bind","fields","reference","action","termination"),
        "S2":("select","bind","perception","action","termination"),
        "S3":("select","bind","perception","fields","termination"),
        "S4":("perception","fields","action","termination"),"S5":()}


class GroundTruthParts:
    def predict(self,*unused):
        return []


def expected_calls(protocol,microwave):
    calls=[
        dict(skill="place_in_microwave",bindings={"object":"bowl","receptacle":f"{microwave}:receptacle"}),
        dict(skill="close_door",bindings={"part":f"{microwave}:door"}),
        dict(skill="press_start",bindings={"part":f"{microwave}:button"}),
    ]
    if protocol=="PB":
        calls.insert(0,dict(skill="place_in_microwave",bindings={"object":"vegetable","receptacle":"bowl:receptacle"}))
    return calls


class SteamOverrides:
    def __init__(self,world,flags,protocol,*,align_enabled):
        self.world=world
        self.flags=set(flags)
        self.protocol=protocol
        self.align_enabled=align_enabled
        self.grasp_height={}

    def has(self,flag):
        return flag in self.flags

    def bound_world(self,inv,snapshot):
        role="receptacle" if inv.skill=="place_in_microwave" else "part"
        owner=snapshot.parts[inv.bindings[role]].proposal.rsplit(":",1)[0]
        if owner in ("bowl",self.world.microwave.name):
            return self.world
        return SteamWorld(self.world.env,microwave=self.world.env.fixtures[owner])

    def align(self,backend,inv,snapshot,*,carrying):
        if inv.skill!="place_in_microwave" and carrying:
            return 0
        controller=PandaOSC(backend.env)
        backoff=0.
        lateral_travel=0.
        world=self.bound_world(inv,snapshot)
        if inv.skill=="place_in_microwave":
            obj=snapshot.parts[inv.bindings["object"]].proposal.removesuffix(":object")
            if not carrying:
                fixture=world.env.sink if obj=="vegetable" else world.env.counter
                point=world.grasp_point(obj)
            elif world.grasped(obj):
                height=controller.tcp()[0][2]
                start=self.grasp_height.setdefault(obj,height)
                key=snapshot.parts[inv.bindings["receptacle"]].proposal
                receiver="bowl" if key=="bowl:receptacle" else "microwave"
                fixture=world.env.counter if receiver=="bowl" else world.microwave
                point,_=world.placement(receiver,item=obj)
                payload=snapshot.parts[inv.bindings["object"]].points
                offset=height-float(np.median(payload[:,2]))
                base_height=float(snapshot.world_from_base[2,3])
                clearance=min(point[2]+offset+.045,base_height+.66)
                if height<max(start+.12,clearance):
                    return 0
                if receiver=="bowl":
                    lateral_travel=.65
            else:
                self.grasp_height.pop(obj,None)
                return 0
        else:
            fixture=world.microwave
            point=world.door().handle if inv.skill=="close_door" else world.button()[0]
            backoff=.18 if inv.skill=="close_door" else .17
            if inv.skill=="press_start":
                lateral_travel=.23
        target,facing=world.parking(fixture,point)
        if backoff:
            target=target+backoff*world.front(fixture)[:2]
        if lateral_travel:
            sideways=np.array([-facing[1],facing[0]])
            target=target+np.clip(np.dot(point[:2]-target,sideways),-lateral_travel,lateral_travel)*sideways
        executed=0

        def actions():
            nonlocal executed
            for _ in range(352):
                if carrying and not world.grasped(obj):
                    break
                pos,rot=controller.base_pose()
                if np.linalg.norm(pos[:2]-target)<.045 and np.dot(rot[:2,0],facing[:2])>.985:
                    break
                executed+=1
                yield controller.align(target,facing,1. if carrying else -1.)

        backend.execute_native(actions())
        return executed

    def bind(self,index,inv,snapshot):
        microwave=self.world.microwave.name
        if inv.skill=="place_in_microwave":
            if self.protocol=="PB" and index==0 and not self.world.status()["vegetable_in_bowl"]:
                requested={"object":"vegetable","receptacle":"bowl:receptacle"}
            else:
                requested={"object":"bowl","receptacle":f"{microwave}:receptacle"}
        else:
            requested={"part":f'{microwave}:{"door" if inv.skill=="close_door" else "button"}'}
        choices={}
        for role,expected in requested.items():
            visible=[part for part in snapshot.parts.values() if part.proposal==expected]
            if not visible:
                raise ValueError(f"Ground-truth binding {role}={expected} is not visible")
            choices[role]=max(visible,key=lambda part:len(part.points)).uid
        return compile_call(inv.skill,choices,{uid:p.kind for uid,p in snapshot.parts.items()},
                            target=inv.target,tolerance=inv.tolerance)

    def done(self,inv,snapshot):
        if inv.skill=="close_door":
            world=self.bound_world(inv,snapshot)
            return world.microwave.is_closed(env=world.env)
        if inv.skill=="press_start":
            return self.bound_world(inv,snapshot).microwave.get_state()["turned_on"]
        state=self.world.status()
        obj=snapshot.parts[inv.bindings["object"]].proposal
        receptacle=snapshot.parts[inv.bindings["receptacle"]].proposal
        if obj=="vegetable" and receptacle=="bowl:receptacle":
            return state["vegetable_in_bowl"]
        if obj=="bowl" and receptacle==self.world.microwave.name+":receptacle":
            return state["bowl_in_microwave"]
        return False

    def fields(self,inv,snapshot,tensor):
        world=self.bound_world(inv,snapshot)
        if inv.skill=="close_door":
            door=world.door()
            physical=dict(axis=door.axis,pivot=door.pivot,coordinate=np.array([door.angle]),contact=door.handle)
        elif inv.skill=="press_start":
            point,direction=world.button()
            physical=dict(axis=direction,contact=point)
        else:
            obj=snapshot.parts[inv.bindings["object"]].proposal.removesuffix(":object")
            target=snapshot.parts[inv.bindings["receptacle"]].proposal
            item=world.grasp_point(obj)
            receiver="bowl" if target=="bowl:receptacle" else "microwave"
            goal,_=world.placement(receiver,item=obj)
            physical=dict(contact=item,goal_point=goal)
        output={}
        for name,role in inv.spec.requests:
            value=physical[name]
            if name!="coordinate":
                pose=snapshot.parts[inv.bindings[role]].world_from_part
                value=pose[:3,:3].T@(value if name=="axis" else value-pose[:3,3])
            output[name]=(tensor(value)[None],tensor([[-6.]]))
        return output

    @staticmethod
    def execute(backend,reference,snapshot):
        controller=PandaOSC(backend.env)
        _,orientation=controller.tcp()
        world=snapshot.world_from_base
        states=[]

        def actions():
            for row in reference:
                position=world[:3,:3]@row[:3]+world[:3,3]
                orientation_delta=Rotation.from_rotvec(world[:3,:3]@row[6:9]).as_matrix()
                native=controller.move(position,orientation_delta@orientation,float(row[9]))
                states.append(native.tolist())
                yield native

        backend.execute_native(actions())
        return states


def run(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not set(ALLOWED)<=set(checkpoint["skills"]) or checkpoint["action_space"] != "robocasa_normalized":
        raise ValueError("An online SteamInMicrowave checkpoint must contain all three native skills")
    offset = args.episode_offset
    stop = offset + args.episodes
    tables = []
    if args.protocol == "PA":
        if args.raw is None:
            raise ValueError("P-A requires --raw pointing to official target demonstrations")
        tables = sorted((args.raw/"data").rglob("*.parquet"))
        if len(tables) < stop:
            raise ValueError(f"Only {len(tables)} target demonstration resets are available, requested through index {stop - 1}")
    backbone_path = args.backbone or Path(checkpoint["backbone"])
    flags=set(args.gt if args.gt is not None else STAGES[args.stage])
    with args.checkpoint.open("rb") as file:
        checkpoint_digest = hashlib.file_digest(file, "sha256").hexdigest()
    source_dir = Path(__file__).parent
    code = ("steam_rollout.py","runtime.py","network.py","native.py","observation.py","steam_world.py","contracts.py",
            "cli.py","steam_button.py")
    source_fingerprint = hashlib.sha256()
    for name in code:
        with (source_dir/name).open("rb") as file:
            source_fingerprint.update(hashlib.file_digest(file,"sha256").digest())
    weights = [*backbone_path.glob("*.safetensors"), backbone_path/"config.json",
               args.capnet_dir/"ckpt.pth", args.capnet_dir/"sam2.1_hiera_large.pt"]
    if args.button_detector is not None:
        weights.append(args.button_detector)
    weight_files = {}
    for path in sorted(weights):
        if path.is_file():
            stat = path.stat()
            weight_files[str(path.resolve())] = [stat.st_size,stat.st_mtime_ns]
    settings = dict(checkpoint_sha256=checkpoint_digest, backbone=str(backbone_path.resolve()),
                    capnet_dir=str(args.capnet_dir.resolve()), size=args.size, capnet_roi=args.capnet_roi,
                    capnet_points=args.capnet_points, video=not args.no_video, device=args.device,
                    perception_device=args.perception_device, max_blocks=args.max_blocks, stage=args.stage,
                    gt=sorted(flags), oracle_status=args.oracle_status, sim_part_mask=args.sim_part_mask,
                    button_detector=str(args.button_detector.resolve()) if args.button_detector is not None else None,
                    base_align=not args.no_base_align, code_sha256=source_fingerprint.hexdigest(), weights=weight_files)
    pending = []
    trials = []
    for index in range(offset, stop):
        seed = args.seed + index
        table = tables[index] if tables else None
        out = args.out / f"{args.protocol}-{index:04d}.json"
        if args.resume and out.is_file():
            result=json.loads(out.read_text())
            if (result.get("evaluation") != settings or result.get("seed") != seed or
                    result.get("protocol") != args.protocol or result.get("episode") != (str(table) if table else None)):
                raise ValueError(f"Evaluation settings changed for {out}; use a separate output directory")
            trials.append(result)
        else:
            pending.append((seed,table,out))
    if not pending:
        print_summary(args.protocol,trials)
        return
    backbone = Backbone(backbone_path, args.device)
    if backbone.width != checkpoint["context_width"]:
        raise ValueError("Checkpoint feature width does not match the frozen backbone")
    model = Network(backbone.width, checkpoint["width"], ca1=checkpoint["ca1"]).to(args.device)
    model.load_state_dict(checkpoint["model"])
    component4=Perception(GroundTruthParts()) if "perception" in flags else perception(args)
    policy = Policy(backbone, model, component4, checkpoint["action_space"],
                    repair_enabled=checkpoint_has_trained_repair(checkpoint,args.checkpoint),
                    exclude_completed_bindings=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for seed,table,out in pending:
        episode = read_episode(args.raw,table) if table is not None else None
        env = make_env(seed=seed, split="target", episode=episode)
        backend = None
        try:
            if episode is not None:
                initial, frame, annotated = reset_pa(env, episode)
            else:
                initial, frame, annotated = env.reset(), None, None
            world = SteamWorld(env)
            before = world.status()
            backend = RoboCasaBackend(env, TASK, args.size, oracle_status=args.oracle_status,
                                      sim_part_mask=args.sim_part_mask or "perception" in flags, initial_obs=initial)
            progress = () if episode is None else (dict(skill="place_in_microwave", status="completed",
                                                        bindings={"object":"vegetable", "receptacle":"bowl:receptacle"}),)
            start = perf_counter()
            invocations=(*(("place_in_microwave",) if episode is None else ()),*ALLOWED)
            overrides=SteamOverrides(world,flags,args.protocol,align_enabled=not args.no_base_align)
            trajectory = policy.run(backend, env.get_ep_meta()["lang"], allowed=ALLOWED,
                                    max_blocks=args.max_blocks, max_invocations=3 if episode else 4,
                                    initial_progress=progress,overrides=overrides,
                                    plan=invocations if "select" in flags else None)
            privileged = ["sim_object_proposals", "calibrated_fixed_fixture", "device_state"]
            privileged.extend(f"gt_{key}" for key in sorted(flags))
            if args.oracle_status:
                privileged.append("placement_predicate")
            if args.sim_part_mask:
                privileged.append("sim_part_mask")
            if overrides.align_enabled:
                privileged.append("base_align")
            result = dict(protocol=args.protocol, seed=seed, frame=frame, episode=str(episode.table) if episode else None,
                          initial=before, state=world.status(), privileged_used=privileged,
                          gt=sorted(flags),stage=args.stage,evaluation=settings,expected_calls=expected_calls(args.protocol,world.microwave.name),
                          elapsed_s=perf_counter()-start, **trajectory)
            if annotated is not None:
                result["annotated_frame"] = annotated
            temp = out.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2))
            temp.replace(out)
            trials.append(result)
            print(out, result["state"], flush=True)
        finally:
            if backend is not None:
                backend.close()
            else:
                env.close()
    print_summary(args.protocol,trials)


def print_summary(protocol,trials):
    successes = sum(row["state"]["official_success"] for row in trials)
    blocks = [block["elapsed_ms"] for row in trials for block in row["trace"] if "elapsed_ms" in block]
    print(json.dumps(dict(protocol=protocol, episodes=len(trials), successes=successes,
                          chunk_ms_p50_p95=np.percentile(blocks,[50,95]).tolist() if blocks else None)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--backbone", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--protocol", choices=("PA","PB"), required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--episode-offset", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Reuse matching episode reports in the output directory")
    parser.add_argument("--max-blocks", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage",choices=STAGES,default="S5")
    parser.add_argument("--gt",nargs="*",choices=SWITCHES,help="Override the stage's default truth flags")
    parser.add_argument("--oracle-status", action="store_true")
    parser.add_argument("--no-base-align",action="store_true")
    parser.add_argument("--sim-part-mask", action="store_true")
    parser.add_argument("--button-detector", type=Path, help="Test the learned dense RGB-D button detector")
    args = parser.parse_args()
    if args.episodes < 1 or args.episode_offset < 0:
        parser.error("--episodes must be positive and --episode-offset nonnegative")
    run(args)


if __name__ == "__main__":
    main()
