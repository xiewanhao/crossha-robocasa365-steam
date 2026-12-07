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
from .steam_world import PandaOSC, SteamWorld, compare_action_layout, make_env, proprio_from_obs, reset_episode, reset_pa, unit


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
        self.reference_blocks = []
        self.calls = []
        self.boundaries = {}

    def run_block(self, skill, phase, command):
        start = perf_counter()
        first = self.steps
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
        if self.capture is not None and actual:
            self.reference_blocks.append([first, self.steps])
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

    def retry_bowl_grasp(self, skill):
        current, rotation = self.osc.tcp()
        self.move(skill, "retry_open", current, rotation, -1., budget=1)
        current, rotation = self.osc.tcp()
        if not self.move(skill, "retry_clear_rim", current + .10 * UP, rotation, -1., budget=4):
            return False

        # A single pad can push the sloped rim away from the other finger.
        # Re-measure the moved bowl and tilt the jaw so the outer pad is lower.
        contact = self.world.grasp_point("bowl")
        outward = self.world.front(self.env.counter)
        rotation = tool_rotation(-UP - .32 * outward, outward)
        if not self.move(skill, "retry_pregrasp", contact + .10 * UP, rotation, -1., budget=5):
            return False
        if not self.move(skill, "retry_approach", contact, rotation, -1., budget=6, tolerance=.008):
            return False
        return self.grip(skill, "bowl", close=True)

    def grasp_bowl_from_side(self,skill,outward):
        # Choose the side with more clearance between the inside finger and the food.
        food,_=self.world.object_pose("vegetable")
        directions=Rotation.from_rotvec(np.array([-35.,35.])[:,None]*math.pi/180.*UP).apply(outward)
        def clearance(direction):
            contact=self.world.grasp_point("bowl",direction=direction,height_offset=.005)
            return np.linalg.norm((contact-.03*direction-food)[:2])
        for direction in sorted(directions,key=clearance,reverse=True):
            current,rotation=self.osc.tcp()
            self.move(skill,"side_grasp_open",current,rotation,-1.,budget=1)
            current,rotation=self.osc.tcp()
            if not self.move(skill,"side_grasp_clear",current+.10*UP,rotation,-1.,budget=5):
                continue
            contact=self.world.grasp_point("bowl",direction=direction,height_offset=.005)
            rotation=tool_rotation(-UP,direction)
            if not self.move(skill,"side_pregrasp",contact+.13*UP,rotation,-1.,budget=6):
                continue
            if self.move(skill,"side_approach",contact,rotation,-1.,budget=8,tolerance=.006):
                if self.grip(skill,"bowl",close=True):
                    return contact,rotation
        return None

    def base_align(self, skill, fixture, point, grip, *, budget=22, backoff=0., lateral_travel=0.):
        target,facing=self.world.parking(fixture,point)
        if backoff:
            target = target + backoff * self.world.front(fixture)[:2]
        if lateral_travel:
            along_counter = np.array([-facing[1], facing[0]])
            error = np.dot(point[:2] - target, along_counter)
            target = target + np.clip(error, -lateral_travel, lateral_travel) * along_counter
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
        grasp_error=None
        if not self.move(skill,"pregrasp",contact+.13*UP,rotation,-1.):
            grasp_error="pregrasp_unreachable"
        elif not self.move(skill,"approach",contact,rotation,-1.,tolerance=.004 if item=="bowl" else .014):
            grasp_error="grasp_point_unreachable"
        elif not self.grip(skill,item,close=True) and (item!="bowl" or not self.retry_bowl_grasp(skill)):
            grasp_error="grasp_failed"
        if grasp_error:
            alternative=self.grasp_bowl_from_side(skill,side) if item=="bowl" else None
            if alternative is None:
                return grasp_error
            contact,rotation=alternative
        lifted = contact + .14 * UP
        goal, _ = self.world.placement(receiver)
        if receiver == "bowl":
            tcp, _ = self.osc.tcp()
            payload, _ = self.world.object_pose(item)
            # A sink can sit below the adjacent counter. Clear the receiving
            # bowl's rim before translating the base with the vegetable.
            lifted[2] = max(tcp[2] + .14, goal[2] + (tcp - payload)[2] + .025)
            clear_sink = tcp + min(.22, lifted[2] - tcp[2]) * UP
            if not self.move(skill, "clear_sink", clear_sink, rotation, 1., tolerance=.025):
                if not self.world.grasped(item):
                    return "payload_lost"
                # Retract toward the base while lifting if the vertical path stalls.
                retry = clear_sink + .085 * side
                if not self.move(skill, "retry_sink_clearance", retry, rotation, 1., budget=7, tolerance=.025):
                    return "sink_clearance_unreachable"
                if not self.world.grasped(item):
                    return "payload_lost"
            lifted += .07 * side
        if not self.move(skill, "lift", lifted, rotation, 1.,
                         tolerance=.023 if receiver == "bowl" else .018):
            return "lift_failed"
        if receiver == "microwave":
            # Pull the bowl clear of the counter before the base translates
            # along it. A vertical lift alone can sweep through appliances.
            clearance = max(.18, float(self.env.objects[item].horizontal_radius) + .04)
            retracted = lifted + clearance * side
            if not self.move(skill, "retract_for_carry", retracted, rotation, 1.):
                return "carry_clearance_unreachable"
            base, _ = self.osc.base_pose()
            carry_height = max(retracted[2], min(goal[2], base[2] + .70))
            raised = retracted.copy()
            raised[2] = carry_height
            if not self.move(skill, "raise_for_carry", raised, rotation, 1.):
                return "carry_height_unreachable"
            carry = base + .035 * side
            carry[2] = carry_height
            if not self.move(skill, "center_payload", carry, rotation, 1.):
                # The tucked position can collide with the wrist or torso.
                carry[:2]=(base-.04*side)[:2]
                if not self.world.grasped(item) or not self.move(skill,"carry_in_front",carry,rotation,1.):
                    return "carry_pose_unreachable"
            if not self.world.grasped(item):
                return "payload_lost"
        if not self.base_align(skill, fixture, goal, 1.,
                               lateral_travel=.65 if receiver == "bowl" else 0.):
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
            # Approach above the lower lip while outside the cavity. Lean
            # the wrist inward so the arm clears itself at the entry height.
            lean = Rotation.from_rotvec(.55 * np.cross(UP, outward)).as_matrix()
            rotation = lean @ rotation
            preplace = goal + lean @ offset + .40 * outward + .07 * UP
        if not self.move(skill, "preplace", preplace, rotation, 1.):
            if outward is not None:
                return "preplace_unreachable"
            # The bowl target already puts the vegetable above the rim. The
            # higher waypoint is unnecessary once the payload is aligned there.
            payload, _ = self.world.object_pose(item)
            if np.linalg.norm((payload - goal)[:2]) > .025 or payload[2] < goal[2]:
                return "preplace_unreachable"
        if not self.world.grasped(item):
            return "payload_lost"
        settle_in_place=False
        if outward is not None:
            tcp, _ = self.osc.tcp()
            object_position, _ = self.world.object_pose(item)
            if not self.move(skill, "insert", goal + tcp - object_position + .05 * UP,
                             rotation, 1., budget=12):
                settle_in_place=self.world.status()["bowl_in_microwave"]
                if not settle_in_place:
                    return "insertion_unreachable"
            if not self.world.grasped(item):
                return "payload_lost"
            tcp, _ = self.osc.tcp()
            object_position, _ = self.world.object_pose(item)
            target = goal + tcp - object_position
            if settle_in_place:
                target[:2]=tcp[:2]
        if not self.move(skill, "place", target, rotation, 1., tolerance=.015):
            clearance=self.osc.tcp()[0][2]-target[2]
            if not (settle_in_place and 0<=clearance<=.035 and self.world.status()["bowl_in_microwave"]):
                return "target_unreachable"
        if not self.grip(skill, item, close=False):
            return "release_failed"
        retreat = target + .12 * UP if outward is None else self.osc.tcp()[0] + .25 * outward
        self.move(skill, "retreat", retreat, rotation, -1., budget=4)
        predicate = "vegetable_in_bowl" if receiver == "bowl" else "bowl_in_microwave"
        return None if self.world.status()[predicate] else "placement_predicate_failed"

    def close_door(self):
        world = self.world
        skill = "close_door"
        door = world.door()
        if world.status()["door_closed"]:
            return None
        if not self.base_align(skill, world.microwave, door.handle, -1., backoff=.18):
            return "door_unreachable"
        door = world.door()
        front = world.front(world.microwave)
        # Push the panel below the handle after going around its free edge.
        # The backed-off stance keeps the end effector clear of the door sweep.
        tcp, _ = self.osc.tcp()
        clear = tcp + max(0., np.dot(door.handle - tcp, front) + .095) * front
        clear[2] = max(tcp[2], door.pivot[2] - .08)
        self.move(skill, "clear_edge", clear, tool_rotation(-front, UP), -1.,
                  budget=14, tolerance=.05)
        tcp, _ = self.osc.tcp()
        door = world.door()
        if np.dot(tcp - door.handle, front) < .06 or abs(tcp[2] - clear[2]) > .045:
            return "door_clear_edge_unreachable"

        radial = .72 * (door.handle - door.pivot) - .06 * UP
        closing = -unit(np.cross(door.axis, radial))
        precontact = door.pivot + radial - .065 * closing
        around = clear + np.dot(precontact - clear, closing) * closing
        around[2] = door.pivot[2] - .23
        below = precontact.copy()
        below[2] = around[2]

        def wrist(tangent):
            return tool_rotation(.70 * tangent - .72 * front, UP)

        orientation = wrist(closing)
        waypoints = (
            ("pass_edge", around, orientation, .024),
            ("below_contact", below, orientation, .039),
            ("precontact", precontact, orientation, .024),
        )
        for phase, point, rotation, tolerance in waypoints:
            if not self.move(skill, phase, point, rotation, -1., budget=14, tolerance=tolerance):
                relaxed={"pass_edge":.034,"precontact":.044}.get(phase,tolerance)
                if np.linalg.norm(self.osc.tcp()[0]-point)>relaxed:
                    return f"door_{phase}_unreachable"

        initial_angle = door.angle
        max_delta = .24
        for _ in range(math.ceil(initial_angle / max_delta) + 5):
            door = world.door()
            if world.status()["door_closed"]:
                self.move(skill, "retreat", self.osc.tcp()[0] + .12 * front, self.osc.tcp()[1], -1., budget=4)
                return None
            delta = min(max_delta, max(door.angle, 0.))
            fraction = np.arange(1, HORIZON + 1) / HORIZON
            turns = Rotation.from_rotvec(-(fraction * delta)[:, None] * door.axis).as_matrix()
            radial = .72 * (door.handle - door.pivot) - .06 * UP
            tangent = -unit(np.cross(door.axis, radial))
            points = door.pivot + turns @ (radial + .018 * tangent)
            current, _ = self.osc.tcp()
            start_offset = current - points[0]
            points += (1. - fraction[:, None]) * start_offset
            poses = zip(points, (wrist(turn @ tangent) for turn in turns))
            self.run_block(skill, "hinge_arc", self.arm_commands(poses, -1.))
        return None if world.status()["door_closed"] else "door_angle_budget"

    def press_start(self):
        skill = "press_start"
        point, direction = self.world.button()
        tcp, rotation = self.osc.tcp()
        front = -direction
        clearance = np.dot(tcp - point, front)
        if clearance < .22:
            self.move(skill, "clear_panel", tcp + (.24 - clearance) * front,
                      rotation, -1., budget=3, tolerance=.045)
        if np.dot(self.osc.tcp()[0] - point, front) < .18:
            return "button_clearance_unreachable"
        if not self.base_align(skill, self.world.microwave, point, -1., backoff=.17, lateral_travel=.23):
            return "button_unreachable"
        tcp, current = self.osc.tcp()
        wrist_up = UP if np.dot(current[:, 0], UP) >= 0. else -UP
        rotation = tool_rotation(direction + .30 * UP, wrist_up)
        ready = point + .082 * front
        low = ready.copy()
        low[2] = min(tcp[2], point[2] - .035)
        if not self.move(skill, "low_ready", low, rotation, 1., tolerance=.035):
            return "button_approach_unreachable"
        if not self.move(skill, "raise_ready", ready, rotation, 1., tolerance=.052):
            return "button_height_unreachable"
        if not self.move(skill, "prepress", point + .035 * front + .018 * UP, rotation, 1., tolerance=.060):
            return "prepress_unreachable"
        self.move(skill, "press", point + .027 * direction + .022 * UP, rotation, 1., budget=6, tolerance=.008)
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
        axis=world.handle_closing_axis()
        if np.dot(axis,self.osc.tcp()[1][:,0])<0:
            axis=-axis
        orientation=tool_rotation(-front,axis)
        if not self.move(skill,"precontact",door.handle+.065*front,orientation,-1.):
            return "door_precontact_unreachable"
        if not self.move(skill,"contact",door.handle-.005*front,orientation,-1.,tolerance=.024):
            return "door_contact_unreachable"
        pose=self.osc.tcp()
        self.run_block(skill,"grasp_handle",self.arm_commands((pose for _ in range(HORIZON)),1.))
        max_step=math.radians(15)
        for _ in range(2*math.ceil(angle_goal/max_step)+4):
            if self.env._check_success():
                return None
            if self.steps>=self.env.horizon:
                break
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

    def save_expert(self, output, seed, *, name=None, initial_progress=(), source_reset=None):
        if not self.capture or not any(not call["error"] and call["stop"]>call["start"] for call in self.calls):
            return
        directory=output / (name or f"seed-{seed:06d}")
        directory.mkdir(parents=True,exist_ok=True)
        state, prop, action, reference=map(np.asarray,zip(*self.capture))
        with gzip.open(directory/"model.xml.gz","wt") as stream:
            stream.write(self.env.model.get_xml())
        temp=directory/"frames.tmp.npz"
        np.savez_compressed(temp, states=state, proprio=prop, action=action, reference=reference)
        temp.replace(directory/"frames.npz")
        meta=dict(split="pretrain", episode=self.env.get_ep_meta(), calls=self.calls, seed=seed,
                  reference_blocks=self.reference_blocks)
        if initial_progress:
            meta["initial_progress"]=list(initial_progress)
        if source_reset is not None:
            meta["source_reset"]=source_reset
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
    offset = getattr(args, "episode_offset", 0)
    stop = offset + args.episodes
    tables = None
    if args.protocol in ("PA","replay"):
        if args.raw is None:
            raise ValueError("Supply the official composite split via --raw")
        tables = sorted((args.raw / "data").rglob("*.parquet"))
        if len(tables) < stop:
            raise ValueError(f"Only {len(tables)} official episodes found, requested through index {stop - 1}")
    results = []
    for index in range(offset, stop):
        seed = args.seed + index
        episode = read_episode(args.raw, tables[index]) if tables is not None else None
        task="OpenMicrowave" if args.protocol=="PC" else "SteamInMicrowave"
        env=make_env(seed=seed,split=args.split,episode=episode,task=task)
        try:
            annotated = None
            if args.protocol == "PA":
                _, frame, annotated = reset_pa(env, episode)
            elif episode is not None:
                frame = 0
                reset_episode(env, episode, frame)
            else:
                frame = None
                env.reset()
            world = SteamWorld(env)
            initial=world.status() if args.protocol!="PC" else dict(door_closed=bool(world.microwave.is_closed(env=env)))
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
            if annotated is not None:
                result["annotated_frame"] = annotated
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
    parser.add_argument("--episode-offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expert-out",type=Path,help="Record pretrain P-B actions and their OSC references")
    args = parser.parse_args()
    if args.episodes < 1 or args.episode_offset < 0:
        parser.error("--episodes must be positive and --episode-offset must be nonnegative")
    if args.expert_out is not None and (args.protocol!="PB" or args.split!="pretrain"):
        parser.error("Expert supervision can only be exported from pretrain P-B rollouts")
    run(args)


if __name__ == "__main__":
    main()
