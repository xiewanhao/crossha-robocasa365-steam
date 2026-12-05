"""Run a trained selector and policy on both SteamInMicrowave protocols."""

import argparse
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
from .runtime import Policy
from .steam_data import TASK, read_episode
from .steam_world import PandaOSC, SteamWorld, make_env, reset_episode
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


class SteamOverrides:
    def __init__(self,world,flags,protocol,*,align_enabled):
        self.world=world
        self.flags=set(flags)
        self.protocol=protocol
        self.align_enabled=align_enabled

    def has(self,flag):
        return flag in self.flags

    def align(self,backend,inv,snapshot,*,carrying):
        if inv.skill!="place_in_microwave" and carrying:
            return 0
        if inv.skill=="place_in_microwave":
            obj=snapshot.parts[inv.bindings["object"]].proposal
            if not carrying:
                fixture=self.world.env.sink if obj=="vegetable" else self.world.env.counter
                point=self.world.grasp_point(obj)
            elif self.world.grasped(obj):
                key=snapshot.parts[inv.bindings["receptacle"]].proposal
                receiver="bowl" if key=="bowl:receptacle" else "microwave"
                fixture=self.world.env.counter if receiver=="bowl" else self.world.microwave
                point,_=self.world.placement(receiver)
            else:
                return 0
        else:
            fixture=self.world.microwave
            point=self.world.door().handle if inv.skill=="close_door" else self.world.button()[0]
        controller=PandaOSC(backend.env)
        target,facing=self.world.parking(fixture,point)
        executed=0

        def actions():
            nonlocal executed
            for _ in range(352):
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
        state=self.world.status()
        if inv.skill=="close_door":
            return state["door_closed"]
        if inv.skill=="press_start":
            return state["turned_on"]
        obj=snapshot.parts[inv.bindings["object"]].proposal
        receptacle=snapshot.parts[inv.bindings["receptacle"]].proposal
        if obj=="vegetable" and receptacle=="bowl:receptacle":
            return state["vegetable_in_bowl"]
        if obj=="bowl" and receptacle==self.world.microwave.name+":receptacle":
            return state["bowl_in_microwave"]
        return False

    def fields(self,inv,snapshot,tensor):
        if inv.skill=="close_door":
            door=self.world.door()
            physical=dict(axis=door.axis,pivot=door.pivot,coordinate=np.array([door.angle]),contact=door.handle)
        elif inv.skill=="press_start":
            point,direction=self.world.button()
            physical=dict(axis=direction,contact=point)
        else:
            obj=snapshot.parts[inv.bindings["object"]].proposal
            target=snapshot.parts[inv.bindings["receptacle"]].proposal
            item=self.world.grasp_point(obj)
            receiver="bowl" if target=="bowl:receptacle" else "microwave"
            goal,_=self.world.placement(receiver)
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
    tables = []
    if args.protocol == "PA":
        if args.raw is None:
            raise ValueError("P-A requires --raw pointing to official target demonstrations")
        tables = sorted((args.raw/"data").rglob("*.parquet"))[:args.episodes]
        if len(tables) != args.episodes:
            raise ValueError(f"Only {len(tables)} target demonstration resets are available")
    backbone = Backbone(args.backbone or Path(checkpoint["backbone"]), args.device)
    if backbone.width != checkpoint["context_width"]:
        raise ValueError("Checkpoint feature width does not match the frozen backbone")
    model = Network(backbone.width, checkpoint["width"], ca1=checkpoint["ca1"]).to(args.device)
    model.load_state_dict(checkpoint["model"])
    flags=set(args.gt if args.gt is not None else STAGES[args.stage])
    component4=Perception(GroundTruthParts()) if "perception" in flags else perception(args)
    policy = Policy(backbone, model, component4, checkpoint["action_space"])
    args.out.mkdir(parents=True, exist_ok=True)
    trials = []
    for trial in range(args.episodes):
        seed = args.seed + trial
        episode = read_episode(args.raw, tables[trial]) if tables else None
        env = make_env(seed=seed, split="target", episode=episode)
        backend = None
        try:
            if episode is not None and episode.names is None:
                reset_episode(env, episode, 0)
                episode.recover_labels(env)
            frame = episode.after_vegetable_place if episode is not None else None
            initial = reset_episode(env, episode, frame) if episode is not None else env.reset()
            world = SteamWorld(env)
            before = world.status()
            if episode is not None and (not before["vegetable_in_bowl"] or before["bowl_in_microwave"]):
                raise ValueError(f"Invalid P-A reset at episode {tables[trial]} frame {frame}")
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
                          gt=sorted(flags),stage=args.stage,elapsed_s=perf_counter()-start, **trajectory)
            out = args.out / f"{args.protocol}-{trial:04d}.json"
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
    successes = sum(row["state"]["official_success"] for row in trials)
    blocks = [block["elapsed_ms"] for row in trials for block in row["trace"] if "elapsed_ms" in block]
    print(json.dumps(dict(protocol=args.protocol, episodes=len(trials), successes=successes,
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
    parser.add_argument("--max-blocks", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage",choices=STAGES,default="S5")
    parser.add_argument("--gt",nargs="*",choices=SWITCHES,help="Override the stage's default truth flags")
    parser.add_argument("--oracle-status", action="store_true")
    parser.add_argument("--no-base-align",action="store_true")
    parser.add_argument("--sim-part-mask", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    run(args)


if __name__ == "__main__":
    main()
