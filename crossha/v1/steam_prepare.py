"""Prepare SteamInMicrowave composite demonstrations for the V1 policy heads."""

import argparse
from dataclasses import dataclass
import gzip
import importlib.util
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .cli import native_assets, perception, split_for
from .contracts import HORIZON, SKILLS, compile_call
from .data import write_episode, pack_frame
from .native import (Rig, labeled_points, native_labels, object_center, proposals_from_meta, reset_demo,
                     resolve_xml, with_distractors, world_from_base)
from .steam_data import BOWL_STEP, Episode, SubtaskAnnotationError, TASK, VEGETABLE_STEP, read_episode
from .steam_world import make_env, reset_episode


BUTTON_FIELD_CONVENTION = "inward_panel_normal"


@dataclass(frozen=True)
class Call:
    skill: str
    roles: dict[str, str]
    start: int
    stop: int
    grasp: int | None = None
    release: int | None = None


def records(episode, microwave):
    for atomic, obj, receiver in ((VEGETABLE_STEP, "vegetable", "bowl:receptacle"),
                                  (BOWL_STEP, "bowl", microwave + ":receptacle")):
        start, grasp = episode.segment(atomic, "pick")
        _, release = episode.segment(atomic, "place")
        yield Call("place_in_microwave", {"object": obj, "receptacle": receiver}, start, release,
                   grasp=grasp, release=min(release, len(episode.states)-1))
    for atomic, skill, part in (("CloseMicrowave", "close_door", "door"),
                                ("TurnOnMicrowave", "press_start", "button")):
        start, stop = episode.segment(atomic, "execute")
        yield Call(skill, {"part": f"{microwave}:{part}"}, start, stop)


def make_rig(episode, assets, size):
    suite = Path(importlib.util.find_spec("robosuite").origin).parent / "models/assets"
    xml = resolve_xml(episode.xml, episode.meta, assets, suite)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    proposals, microwave = proposals_from_meta(episode.meta, TASK)
    return Rig(model, data, with_distractors(proposals, episode.meta), size), microwave


def attach_replay_labels(episode, assets):
    if episode.names is not None:
        return "official_parquet"
    env = make_env(seed=0, episode=episode)
    try:
        reset_episode(env, episode, 0, assets)
        return episode.recover_labels(env)
    finally:
        env.close()


def object_transform(model, data, name):
    for body in (name, name + "_main"):
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
        if index >= 0:
            return data.xpos[index].copy(), data.xmat[index].reshape(3, 3).copy()
    raise ValueError(f"Missing body for {name}")


def place_targets(call, episode, rig):
    model, data = rig.model, rig.data
    obj = rig.proposals[call.roles["object"]].owner
    receiver = rig.proposals[call.roles["receptacle"]].owner
    reset_demo(model, data, episode.states[call.release])
    goal = object_center(model, data, obj)
    origin, rot = object_transform(model, data, receiver)
    goal_local = rot.T @ (goal - origin)
    reset_demo(model, data, episode.states[call.grasp])
    origin, rot = object_transform(model, data, obj)
    prop = episode.proprio[call.grasp]
    tcp = (world_from_base(prop) @ np.r_[prop[7:10], 1.])[:3]
    grasp_local = rot.T @ (tcp - origin)
    return obj, receiver, grasp_local, goal_local


def measured_fields(call, rig, candidates, placement):
    if placement is None:
        proposal = rig.proposals[call.roles["part"]]
        return native_labels(call.skill, rig.model, rig.data, proposal, candidates["part"].points)
    item, receiver, tcp, goal = placement
    item_pos, item_rot = object_transform(rig.model, rig.data, item)
    target_pos, target_rot = object_transform(rig.model, rig.data, receiver)
    return dict(contact=item_pos + item_rot @ tcp, goal_point=target_pos + target_rot @ goal)


def demonstrated_tcp_reference(episode, step, count):
    """Express the measured next TCP poses in the window's initial base frame."""
    proprio = episode.proprio
    initial = proprio[step]
    future = proprio[np.minimum(np.arange(step + 1, step + count + 1), len(proprio) - 1)]
    base = Rotation.from_quat(initial[3:7])
    future_base = Rotation.from_quat(future[:, 3:7])
    world_tcp = future[:, :3] + future_base.apply(future[:, 7:10])
    position = base.inv().apply(world_tcp - initial[:3])
    orientation = base.inv() * future_base * Rotation.from_quat(future[:, 10:14])
    rotation = (orientation * Rotation.from_quat(initial[10:14]).inv()).as_rotvec()
    grip = np.where(episode.action[step:step+count, 11] >= .5, 1., -1.)
    return np.column_stack((position, position - initial[7:10], rotation, grip)).astype(np.float32)


def check_cached_call(path, skill, reference_source):
    with np.load(path, allow_pickle=False) as cached:
        meta = json.loads(str(cached["meta"]))
    if meta.get("reference_source") != reference_source:
        raise ValueError(f"Reference source changed for {path}; use a separate output directory")
    if skill == "press_start" and meta.get("field_convention") != BUTTON_FIELD_CONVENTION:
        raise ValueError(f"Button field convention changed for {path}; prepare it in a separate output directory")


def prepare_episode(episode, assets, perception_model, output, stride, size, fallback, *, demo_tcp_reference=False):
    label_source = attach_replay_labels(episode, assets)
    rig, microwave = make_rig(episode, assets, size)
    progress = []
    report = []
    try:
        for index, call in enumerate(records(episode, microwave)):
            path = output / f"{episode.table.stem}-{index}-{call.skill}.npz"
            report_row = dict(skill=call.skill, output=str(path), label_source=label_source)
            reference_source = "measured_demo_tcp" if demo_tcp_reference else None
            convention = BUTTON_FIELD_CONVENTION if call.skill == "press_start" else None
            if path.exists():
                check_cached_call(path,call.skill,reference_source)
                report.append({**report_row, "cached": True})
            else:
                rows, missed = prepare_call(call, episode, rig, perception_model, stride, fallback,
                                             demo_tcp_reference=demo_tcp_reference)
                report.append({**report_row, "windows": len(rows), "missed": missed})
                if rows:
                    write_episode(path, rows, skill=call.skill, layout=str(episode.meta["layout_id"]),
                                  instruction=episode.meta["lang"], space="robocasa_normalized",
                                  source=str(episode.table), progress=progress, label_source=label_source,
                                  reference_source=reference_source, field_convention=convention)
            progress.append(dict(skill=call.skill, bindings=call.roles, status="completed"))
    finally:
        rig.close()
    return report


def prepare_call(call, episode, rig, perception_model, stride, fallback, references=None, *,
                 demo_tcp_reference=False, reference_blocks=None):
    past = np.arange(-7, 1)
    placement = place_targets(call, episode, rig) if call.grasp is not None else None
    rows, missed = [], 0
    perception_model.reset()
    windows = [(step, min(step+HORIZON,call.stop)) for step in range(call.start,call.stop,stride)]
    if reference_blocks is not None:
        blocks = [(begin,end) for begin,end in reference_blocks if call.start<=begin<end<=call.stop]
        if not blocks:
            raise ValueError(f"Missing paired OSC reference blocks for {episode.table}/{call.skill}")
        windows = blocks[::max(1, (stride+HORIZON-1)//HORIZON)]
    for step, stop in windows:
        reset_demo(rig.model, rig.data, episode.states[step])
        packet = rig.frame(step // stride, episode.proprio[step],
                           history=episode.proprio[np.maximum(0, step + past)])
        if fallback and "part" in call.roles:
            key = call.roles["part"]
            cloud = labeled_points(rig.model, rig.data, rig.proposals[key], key, packet.cameras)
            if cloud is not None:
                packet.part_mask_fallback[key] = cloud
        snap = perception_model.update(packet)
        candidates = {}
        for role, intended in call.roles.items():
            options = [part for part in snap.parts.values() if part.proposal == intended]
            if options:
                candidates[role] = max(options, key=lambda part: len(part.points))
        if candidates.keys() != call.roles.keys():
            missed += 1
            continue
        for candidate in candidates.values():
            if candidate.source == "sim_part_mask":
                candidate.source = "sim_supervision"
        labels = measured_fields(call, rig, candidates, placement)
        bindings = {role: part.uid for role, part in candidates.items()}
        invocation = compile_call(call.skill, bindings, {uid: p.kind for uid, p in snap.parts.items()})
        count = stop - step
        action = np.zeros((HORIZON, 12), np.float32)
        action[:count] = episode.action[step:step+count]
        ref=None
        if demo_tcp_reference:
            ref=demonstrated_tcp_reference(episode,step,count)
        elif references is not None:
            ref=references[step:step+count]
        if ref is not None:
            ref=np.pad(ref,((0,HORIZON-count),(0,0)),mode="edge")
        rows.append(pack_frame(snap,invocation,labels,action,np.arange(HORIZON)<count,reference=ref))
    return rows, missed


def prepare_expert(manifest, assets, perception_model, out, args):
    source=json.loads(manifest.read_text())
    if source["split"]!="pretrain":
        raise ValueError(f"Expert source is not from pretrain: {manifest}")
    root=manifest.parent
    with gzip.open(root/"model.xml.gz","rt") as stream:
        model_xml=stream.read()
    with np.load(root/"frames.npz",allow_pickle=False) as frames:
        ep=Episode(manifest,source["episode"],model_xml,frames["states"],frames["action"],frames["proprio"],None,None,None)
        references=frames["reference"]
    if references.shape!=(len(ep.states),10) or not np.isfinite(references).all():
        raise ValueError(f"Invalid expert references: {manifest}")
    blocks=source.get("reference_blocks")
    if blocks is not None:
        boundaries=[(start,stop) for start,stop in blocks]
        if (not boundaries or boundaries[0][0]!=0 or boundaries[-1][1]!=len(ep.states)
                or any(not 0<stop-start<=HORIZON for start,stop in boundaries)
                or any(left[1]!=right[0] for left,right in zip(boundaries,boundaries[1:]))):
            raise ValueError(f"Invalid OSC reference block boundaries: {manifest}")
    reference_source="commanded_osc_blocks" if blocks is not None else "commanded_osc"
    rig,microwave=make_rig(ep,assets,args.size)
    split=split_for(ep.meta["layout_id"])
    progress=list(source.get("initial_progress",()))
    try:
        for index, record in enumerate(source["calls"]):
            if record["error"] or record["stop"]<=record["start"]:
                continue
            skill=record["skill"]
            roles=record["bindings"].copy()
            if "part" in roles:
                roles["part"]=f'{microwave}:{roles["part"]}'
            if "receptacle" in roles:
                receiver=roles["receptacle"]
                roles["receptacle"]=(microwave if receiver=="microwave" else receiver)+":receptacle"
            call=Call(skill,roles,record["start"],record["stop"],record.get("grasp"),record.get("release"))
            destination=out/split/f'{root.name}-{index}-{skill}.npz'
            if destination.exists():
                check_cached_call(destination,skill,reference_source)
            else:
                data,missed=prepare_call(call,ep,rig,perception_model,args.stride,args.annotation_fallback,references,
                                         reference_blocks=blocks)
                if data:
                    write_episode(destination,data,skill=skill,layout=str(ep.meta["layout_id"]),
                                  instruction=ep.meta["lang"],space="robocasa_normalized",source=str(manifest),
                                  progress=progress,label_source="scripted_osc",reference_source=reference_source,
                                  field_convention=BUTTON_FIELD_CONVENTION if skill=="press_start" else None)
                print(json.dumps(dict(episode=str(manifest),skill=skill,windows=len(data),missed=missed)),flush=True)
            progress.append(dict(skill=skill,bindings=roles,status="completed"))
    finally:
        rig.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources=parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--raw", type=Path, help="The pretrain demonstration split")
    sources.add_argument("--expert", type=Path, help="Recorded pretrain S0 rollouts")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--capnet-dir", type=Path, required=True)
    parser.add_argument("--perception-device", default="cuda")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--capnet-roi", type=int, default=644)
    parser.add_argument("--capnet-points", type=int, default=24576)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--annotation-fallback", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--target-eval",action="store_true",help="Prepare target data exclusively under the test directory")
    parser.add_argument("--demo-tcp-reference",action="store_true",
                        help="Pair pretrain demo actions with measured next TCP poses")
    args = parser.parse_args()
    if min(args.size,args.stride)<1 or (args.episodes is not None and args.episodes<1):
        parser.error("Size, stride and episode limits must be positive")
    if args.demo_tcp_reference and (args.expert is not None or args.target_eval):
        parser.error("Measured demo TCP references require --raw from the pretrain split")
    assets = native_assets(args)
    if args.expert is not None:
        if args.target_eval:
            parser.error("Target preparation requires official target demonstrations")
        manifests=sorted(args.expert.glob("*/source.json"))[:args.episodes]
        if not manifests:
            raise FileNotFoundError(f"No successful pretrain expert invocations in {args.expert}")
        model=perception(args)
        for manifest in manifests:
            prepare_expert(manifest,assets,model,args.out,args)
        return
    source_path = args.raw / "source.json"
    expected="target" if args.target_eval else "pretrain"
    if not source_path.is_file() or not json.loads(source_path.read_text())["path"].startswith(expected+"/"):
        parser.error(f"This command requires a provenance-verified {expected} split")
    tables = sorted((args.raw / "data").rglob("*.parquet"))[:args.episodes]
    if not tables:
        raise FileNotFoundError(f"No training episodes in {args.raw}")
    model = perception(args)
    rejected=[]
    for table in tables:
        episode = read_episode(args.raw, table)
        split = "test" if args.target_eval else split_for(episode.meta["layout_id"])
        try:
            report=prepare_episode(episode,assets,model,args.out/split,args.stride,args.size,args.annotation_fallback,
                                   demo_tcp_reference=args.demo_tcp_reference)
        except SubtaskAnnotationError as err:
            rejected.append(dict(episode=str(table),split=split,error=str(err)))
            print(json.dumps(rejected[-1]),flush=True)
            continue
        print(json.dumps(dict(episode=str(table), split=split, calls=report)), flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    report=dict(episodes=len(tables),rejected=len(rejected),rejections=rejected)
    (args.out/"annotation_audit.json").write_text(json.dumps(report,indent=2))
    if len(rejected)==len(tables):
        raise ValueError("Every episode failed annotation validation")


if __name__ == "__main__":
    main()
