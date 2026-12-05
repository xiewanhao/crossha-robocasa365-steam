"""Privileged S0 reference execution and official action replay for SteamInMicrowave."""

import argparse
import gzip
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from .contracts import HORIZON, compile_call
from .steam_data import read_episode
from .steam_world import PandaOSC, SteamWorld, compare_action_layout, make_env, proprio_from_obs, reset_episode, unit


UP = np.array([0., 0., 1.])
GT = ["select", "bind", "perception", "fields", "reference", "action", "termination"]


def tool_rotation(approach, lateral):
    z = unit(approach)
    x = unit(lateral - np.dot(lateral, z) * z)
    return np.column_stack([x, np.cross(z, x), z])


def pose_path(start, end):
    p, r = start
    goal, target_r = end
    delta = goal - p
    vector = Rotation.from_matrix(target_r @ r.T).as_rotvec()
    limit = max(1., np.linalg.norm(delta) / .13, np.linalg.norm(vector) / .65)
    fractions = np.arange(1, HORIZON + 1) / (HORIZON * limit)
    rotations = Rotation.from_rotvec(fractions[:, None] * vector).as_matrix() @ r
    return zip(p + fractions[:, None] * delta, rotations)


class ScriptedExpert:
    def __init__(self, env, *, record=False):
        self.env = env
        self.world = SteamWorld(env)
        self.osc = PandaOSC(env)
        self.trace = []
        self.steps = 0
        self.capture = [] if record else None
        self.calls = []
        self.boundaries = {}

    def run_block(self, skill, phase, command):
        start = perf_counter()
        actual = []
        for action, reference in command:
            if self.env._check_success() or self.steps >= self.env.horizon:
                break
            if self.capture is not None:
                observation=self.env._get_observations(force_update=True)
                self.capture.append((self.env.sim.get_state().flatten(), proprio_from_obs(observation),
                                     np.r_[action[7:],action[:7]], reference))
            self.env.step(action)
            self.steps += 1
            actual.append(np.asarray(action).tolist())
        self.trace.append(dict(skill=skill, phase=phase, steps=len(actual), action_native=actual,
                               elapsed_ms=(perf_counter() - start) * 1000))

    def arm_commands(self, path, grip):
        start, start_rotation = self.osc.tcp()
        base, base_rotation = self.osc.composite.get_controller_base_pose("right")
        for position, rotation in path:
            ref_rot = Rotation.from_matrix(rotation @ start_rotation.T).as_rotvec()
            reference = np.r_[base_rotation.T @ (position-base), base_rotation.T @ (position-start),
                              base_rotation.T @ ref_rot, grip]
            yield self.osc.move(position, rotation, grip), reference

    def base_commands(self, target, facing, grip):
        for _ in range(HORIZON):
            pos, ori = self.osc.tcp()
            base, base_rotation = self.osc.composite.get_controller_base_pose("right")
            reference = np.r_[base_rotation.T @ (pos-base), np.zeros(6), grip]
            yield self.osc.align(target, facing, grip), reference

    def move(self, skill, phase, target, rotation, grip, *, budget=8, tolerance=.018):
        for _ in range(budget):
            current, ori = self.osc.tcp()
            self.run_block(skill, phase, self.arm_commands(pose_path((current, ori), (target, rotation)), grip))
            current, _ = self.osc.tcp()
            if np.linalg.norm(target - current) <= tolerance or self.env._check_success():
                return True
            if self.steps >= self.env.horizon:
                break
        return False

    def grip(self, skill, name, close):
        pose = self.osc.tcp()
        self.run_block(skill, "close_gripper" if close else "open_gripper",
                       self.arm_commands((pose for _ in range(HORIZON)), 1. if close else -1.))
        self.boundaries["grasp" if close else "release"]=max(0,self.steps-1)
        return self.world.grasped(name) == close

    def base_align(self, skill, fixture, point, grip, *, budget=22):
        target,facing=self.world.parking(fixture,point)
        for _ in range(budget):
            base, rotation = self.osc.base_pose()
            forward = rotation[:2, 0]
            if np.linalg.norm(base[:2] - target) < .045 and np.dot(forward, facing[:2]) > .985:
                return True
            self.run_block(skill, "base_align", self.base_commands(target, facing, grip))
            if self.steps >= self.env.horizon:
                break
        return False

    def place(self, item, receiver):
        skill = "place_in"
        source = self.env.sink if item == "vegetable" else self.env.counter
        fixture = self.env.counter if receiver == "bowl" else self.world.microwave
        contact=self.world.grasp_point(item)
        if not self.base_align(skill, source, contact, -1.):
            return "source_unreachable"
        contact=self.world.grasp_point(item)
        side = self.world.front(source)
        closing_axis=side if item=="bowl" else np.cross(UP,side)
        rotation=tool_rotation(-UP,closing_axis)
        if not self.move(skill, "pregrasp", contact + .13 * UP, rotation, -1.):
            return "pregrasp_unreachable"
        if not self.move(skill, "approach", contact, rotation, -1., tolerance=.004 if item == "bowl" else .014):
            return "grasp_point_unreachable"
        if not self.grip(skill, item, close=True):
            return "grasp_failed"
        if not self.move(skill, "lift", contact + .14 * UP, rotation, 1.):
            return "lift_failed"
        goal, outward = self.world.placement(receiver)
        if not self.base_align(skill, fixture, goal, 1.):
            return "receiver_unreachable"
        if not self.world.grasped(item):
            return "payload_lost"
        tcp, rotation = self.osc.tcp()
        object_position, _ = self.world.object_pose(item)
        offset = tcp - object_position
        goal, outward = self.world.placement(receiver)
        target = goal + offset
        if outward is None:
            preplace = target + .10 * UP
        else:
            preplace = target + .22 * outward + .025 * UP
        if not self.move(skill, "preplace", preplace, rotation, 1.):
            return "preplace_unreachable"
        if not self.move(skill, "place", target, rotation, 1., tolerance=.015):
            return "target_unreachable"
        if not self.grip(skill, item, close=False):
            return "release_failed"
        retreat = .12 * UP if outward is None else .17 * outward
        self.move(skill, "retreat", target + retreat, rotation, -1., budget=4)
        predicate = "vegetable_in_bowl" if receiver == "bowl" else "bowl_in_microwave"
        return None if self.world.status()[predicate] else "placement_predicate_failed"

    def close_door(self):
        world = self.world
        skill = "close_door"
        door = world.door()
        if world.status()["door_closed"]:
            return None
        if not self.base_align(skill, world.microwave, door.handle, -1.):
            return "door_unreachable"
        door = world.door()
        front = world.front(world.microwave)
        handle_vector = door.handle - door.pivot
        closing = -unit(np.cross(door.axis, handle_vector))
        rotation = tool_rotation(closing, UP)
        if not self.move(skill, "precontact", door.handle - .08 * closing, rotation, -1.):
            return "door_precontact_unreachable"
        initial_angle = door.angle
        max_delta = math.radians(15)
        for _ in range(math.ceil(initial_angle / max_delta) + 2):
            door = world.door()
            if world.status()["door_closed"]:
                self.move(skill, "retreat", self.osc.tcp()[0] + .12 * front, self.osc.tcp()[1], -1., budget=4)
                return None
            delta = min(max_delta, max(door.angle, 0.))
            fraction = np.arange(1, HORIZON + 1) / HORIZON
            turns = Rotation.from_rotvec(-(fraction * delta)[:, None] * door.axis).as_matrix()
            radial = door.handle - door.pivot
            tangent = -unit(np.cross(door.axis, radial))
            points = door.pivot + turns @ (radial + .012 * tangent)
            current, _ = self.osc.tcp()
            start_offset = current - points[0]
            points += (1. - fraction[:, None]) * start_offset
            orientation = tool_rotation(tangent, UP)
            self.run_block(skill,"hinge_arc",self.arm_commands(((p,r@orientation) for p,r in zip(points,turns)),-1.))
        return None if world.status()["door_closed"] else "door_angle_budget"

    def press_start(self):
        skill = "press_start"
        point, direction = self.world.button()
        if not self.base_align(skill, self.world.microwave, point, -1.):
            return "button_unreachable"
        rotation = tool_rotation(direction, UP)
        if not self.move(skill, "prepress", point - .03 * direction, rotation, 1.):
            return "prepress_unreachable"
        self.move(skill, "press", point + .022 * direction, rotation, 1., budget=6, tolerance=.006)
        return None if self.world.status()["turned_on"] else "device_did_not_turn_on"

    def open_door(self):
        world=self.world
        skill="open_door"
        joint=world.microwave.door_joint_names[0]
        joint_id=self.env.sim.model.joint_name2id(joint)
        angle_goal=float(np.max(np.abs(self.env.sim.model.jnt_range[joint_id])))
        door=world.door()
        if not self.base_align(skill,world.microwave,door.handle,-1.):
            return "door_unreachable"
        door=world.door()
        front=world.front(world.microwave)
        orientation=tool_rotation(-front,UP)
        if not self.move(skill,"precontact",door.handle+.065*front,orientation,-1.):
            return "door_precontact_unreachable"
        if not self.move(skill,"contact",door.handle,orientation,-1.,tolerance=.012):
            return "door_contact_unreachable"
        pose=self.osc.tcp()
        self.run_block(skill,"grasp_handle",self.arm_commands((pose for _ in range(HORIZON)),1.))
        max_step=math.radians(15)
        for _ in range(math.ceil(angle_goal/max_step)+2):
            if self.env._check_success():
                return None
            door=world.door()
            position,orientation=self.osc.tcp()
            step=max(0.,min(max_step,angle_goal-door.angle))
            rotations=Rotation.from_rotvec((np.arange(1,HORIZON+1)/HORIZON*step)[:,None]*door.axis).as_matrix()
            positions=door.pivot+rotations@(position-door.pivot)
            self.run_block(skill,"hinge_arc",self.arm_commands(zip(positions,rotations@orientation),1.))
        return None if self.env._check_success() else "door_angle_budget"

    def run(self, protocol):
        world = self.world
        steps = []
        if protocol == "PB":
            steps.append(("place_in", {"object": "vegetable", "receptacle": "bowl"}, self.place, ("vegetable", "bowl")))
        steps.extend((("place_in", {"object": "bowl", "receptacle": "microwave"}, self.place, ("bowl", "microwave")),
                      ("close_door", {"part": "door"}, self.close_door, ()),
                      ("press_start", {"part": "button"}, self.press_start, ())))
        outcomes = []
        for skill, bindings, execute, args in steps:
            # Use existing typed contracts for all roles. The shared placement
            # contract does not depend on the recipient's fixture category.
            kinds = dict(object="object", receptacle="receptacle", part="door" if skill == "close_door" else "button")
            contract = "place_in_microwave" if skill == "place_in" else skill
            compile_call(contract, bindings, {instance: kinds[role] for role, instance in bindings.items()})
            first=self.steps
            self.boundaries={}
            ended = execute(*args)
            self.calls.append(dict(skill=contract,start=first,stop=self.steps,bindings=bindings,error=ended,**self.boundaries))
            outcomes.append(dict(skill=skill, bindings=bindings, error=ended, state=world.status(), step=self.steps))
            if ended or world.status()["official_success"]:
                break
        return dict(protocol=protocol, gt=GT, privileged_used=[*world.privileged_used, "base_align"],
                    state=world.status(), skills=outcomes, trace=self.trace)

    def save_expert(self, output, seed):
        if not self.capture or not any(not call["error"] and call["stop"]>call["start"] for call in self.calls):
            return
        directory=output / f"seed-{seed:06d}"
        directory.mkdir(parents=True,exist_ok=True)
        state, prop, action, reference=map(np.asarray,zip(*self.capture))
        with gzip.open(directory/"model.xml.gz","wt") as stream:
            stream.write(self.env.model.get_xml())
        temp=directory/"frames.tmp.npz"
        np.savez_compressed(temp, states=state, proprio=prop, action=action, reference=reference)
        temp.replace(directory/"frames.npz")
        meta=dict(split="pretrain", episode=self.env.get_ep_meta(), calls=self.calls, seed=seed)
        temp=directory/"source.tmp"
        temp.write_text(json.dumps(meta,indent=2))
        temp.replace(directory/"source.json")


def replay(env, episode):
    world = SteamWorld(env)
    for step, recorded in enumerate(episode.action):
        action = compare_action_layout(env, recorded) if step == 0 else np.r_[recorded[5:], recorded[:5]]
        env.step(action)
        if env._check_success():
            break
    return dict(protocol="official_action_replay", step=step + 1, state=world.status())


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    tables = None
    if args.protocol in ("PA","replay"):
        if args.raw is None:
            raise ValueError("Supply the official composite split via --raw")
        tables = sorted((args.raw / "data").rglob("*.parquet"))
        if len(tables) < args.episodes:
            raise ValueError(f"Only {len(tables)} official episodes found, requested {args.episodes}")
    results = []
    for index in range(args.episodes):
        seed = args.seed + index
        episode = read_episode(args.raw, tables[index]) if tables is not None else None
        task="OpenMicrowave" if args.protocol=="PC" else "SteamInMicrowave"
        env=make_env(seed=seed,split=args.split,episode=episode,task=task)
        try:
            if episode is not None:
                if args.protocol == "PA" and episode.names is None:
                    reset_episode(env, episode, 0)
                    episode.recover_labels(env)
                frame = episode.after_vegetable_place if args.protocol == "PA" else 0
                reset_episode(env, episode, frame)
            else:
                frame = None
                env.reset()
            world = SteamWorld(env)
            initial=world.status() if args.protocol!="PC" else dict(door_closed=bool(world.microwave.is_closed(env=env)))
            if args.protocol == "PA" and (not initial["vegetable_in_bowl"] or initial["bowl_in_microwave"]):
                raise ValueError(f"Official label did not identify the requested P-A state: {episode.table} frame {frame}")
            if args.protocol!="PC" and (initial["turned_on"] or not world.microwave.is_open(env=env)):
                raise ValueError(f"Unexpected SteamInMicrowave initial door or power state: {initial}")
            if args.protocol=="replay":
                result=replay(env,episode)
            else:
                expert=ScriptedExpert(env,record=args.expert_out is not None)
                if args.protocol=="PC":
                    if not initial["door_closed"]:
                        raise ValueError("OpenMicrowave did not initialize with a closed door")
                    reason=expert.open_door()
                    result=dict(protocol="PC",gt=GT,privileged_used=[*world.privileged_used,"base_align"],
                                state=dict(official_success=bool(env._check_success()),door_angle=world.door().angle),
                                reason=reason,trace=expert.trace)
                else:
                    result=expert.run(args.protocol)
                if args.expert_out is not None:
                    expert.save_expert(args.expert_out,seed)
            result.update(seed=seed, initial=initial, frame=frame, episode=str(episode.table) if episode else None)
            out = args.out / f"{args.protocol}-{index:04d}.json"
            temp = out.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2))
            temp.replace(out)
            results.append(result)
            print(out, result["state"], flush=True)
        finally:
            env.close()
    successes = sum(row["state"]["official_success"] for row in results)
    print(f"{args.protocol}: {successes}/{len(results)} successes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=("PA", "PB", "PC", "replay"), required=True)
    parser.add_argument("--split", choices=("target", "pretrain"), default="target")
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expert-out",type=Path,help="Record pretrain P-B actions and their OSC references")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.expert_out is not None and (args.protocol!="PB" or args.split!="pretrain"):
        parser.error("Expert supervision can only be exported from pretrain P-B rollouts")
    run(args)


if __name__ == "__main__":
    main()
