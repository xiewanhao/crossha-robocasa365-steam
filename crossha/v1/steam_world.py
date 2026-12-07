"""Native PandaOmron IO and privileged measurements for the SteamInMicrowave experiment."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .native import PROPRIO, microwave_button_pose, raw_action_order, resolve_xml, restore_env_state, sim_arrays
from .steam_data import BOWL_STEP, TASK, SubtaskAnnotationError


def make_env(*, seed, split=None, size=512, render=False, episode=None, task=TASK):
    import robosuite
    from robocasa.utils.dataset_registry import ATOMIC_TASK_DATASETS, COMPOSITE_TASK_DATASETS
    from robocasa.utils.env_utils import create_env

    tasks=COMPOSITE_TASK_DATASETS if task in COMPOSITE_TASK_DATASETS else ATOMIC_TASK_DATASETS
    options = dict(seed=seed, camera_heights=size, camera_widths=size,
                   use_camera_obs=render, has_offscreen_renderer=render, horizon=tasks[task]["horizon"])
    # create_env declares these two kwargs itself. Disable cameras on the native
    # constructor for physics-only runs rather than shadowing those arguments.
    from robosuite.controllers import load_composite_controller_config

    if episode is None and render:
        options.pop("use_camera_obs")
        options.pop("has_offscreen_renderer")
        return create_env(task, split=split, **options)
    from .native import CAMERAS

    options.update(robots="PandaOmron", controller_configs=load_composite_controller_config(robot="PandaOmron"),
                   camera_names=list(CAMERAS), has_renderer=False, ignore_done=True)
    if not render:
        # This robosuite backend frees the old simulation before a hard reset.
        # Without either renderer enabled, it does not create a viewer.
        options["renderer"] = "mujoco"
    if episode is not None:
        options["layout_and_style_ids"] = [(episode.meta["layout_id"], episode.meta["style_id"])]
    elif split == "target":
        options.update(obj_instance_split="target", layout_and_style_ids=list(zip(range(1, 11), range(1, 11))))
    elif split == "pretrain":
        options.update(obj_instance_split="pretrain", layout_ids=-2, style_ids=-2)
    return robosuite.make(task, **options)


def reset_episode(env, episode, frame, assets=None):
    import robocasa
    import robosuite

    if not 0 <= frame < len(episode.states):
        raise IndexError(f"Replay frame is out of range: {frame}")
    if assets is None:
        assets = Path(robocasa.__file__).parent / "models/assets"
    suite_assets = Path(robosuite.__file__).parent / "models/assets"
    model = resolve_xml(episode.xml, episode.meta, assets, suite_assets)
    env.set_ep_meta(deepcopy(episode.meta))
    env.reset()
    env.reset_from_xml_string(env.edit_model_xml(model))
    env.sim.reset()
    restore_env_state(env, episode.states[frame])
    # Flat MuJoCo state excludes the fixture's Python power latch. Both P-A and
    # initial demonstrate-action replay begin before any microwave activation.
    if env.microwave.get_state()["turned_on"]:
        raise ValueError("Unexpected active microwave after a pre-activation demonstration reset")
    return env._get_observations(force_update=True)


def reset_pa(env, episode, assets=None):
    """Restore the first eligible post-placement state before the recorded bowl pickup."""
    if episode.names is None:
        reset_episode(env, episode, 0, assets)
        episode.recover_labels(env)
    annotated = episode.after_vegetable_place
    _, pickup_end = episode.segment(BOWL_STEP, "pick")
    observation = reset_episode(env, episode, annotated, assets)
    world = SteamWorld(env)
    for frame in range(annotated, pickup_end):
        if frame != annotated:
            restore_env_state(env, episode.states[frame])
        state = world.status()
        if (state["vegetable_in_bowl"] and not state["bowl_in_microwave"] and not state["turned_on"]
                and world.microwave.is_open(env=env) and not world.grasped("bowl")):
            if frame != annotated:
                observation = reset_episode(env, episode, frame, assets)
            return observation, frame, annotated
    raise SubtaskAnnotationError(f"No eligible P-A start from frame {annotated} through bowl pickup: {episode.table}")


def unit(vector):
    norm = np.linalg.norm(vector)
    if norm < 1e-8:
        raise ValueError("Undefined direction")
    return np.asarray(vector, dtype=float) / norm


@dataclass
class DoorState:
    pivot: np.ndarray
    axis: np.ndarray
    angle: float
    handle: np.ndarray


class SteamWorld:
    """MuJoCo-backed labels and termination predicates, kept out of learned observations."""

    privileged_used = ("fixture_geometry", "object_poses", "grasp_contact", "termination")

    def __init__(self, env, *, microwave=None):
        self.env = env
        self.microwave=microwave if microwave is not None else getattr(env,"microwave",None) or env.fxtr

    def door(self):
        import mujoco

        model, data = self.env.sim.model, self.env.sim.data
        joint_name = self.microwave.door_joint_names[0]
        joint_id = model.joint_name2id(joint_name)
        low, high = model.jnt_range[joint_id]
        sign = -1. if abs(low) > abs(high) else 1.
        name = self.microwave.handle_name
        geom = mujoco.mj_name2id(model._model, mujoco.mjtObj.mjOBJ_GEOM, name)
        handle = data.geom_xpos[geom] if geom >= 0 else data.body_xpos[model.body_name2id(name)]
        return DoorState(data.xanchor[joint_id].copy(), sign * data.xaxis[joint_id].copy(),
                         float(sign * data.qpos[model.get_joint_qpos_addr(joint_name)]),
                         handle.copy())

    def handle_closing_axis(self):
        import mujoco

        model, data = self.env.sim.model, self.env.sim.data
        geom = mujoco.mj_name2id(model._model,mujoco.mjtObj.mjOBJ_GEOM,self.microwave.handle_name)
        up = np.array([0.,0.,1.])
        if geom < 0:
            return up
        rotation=data.geom_xmat[geom].reshape(3,3)
        if model.geom_type[geom]==mujoco.mjtGeom.mjGEOM_MESH:
            mesh=model.geom_dataid[geom]
            start=model.mesh_vertadr[mesh]
            vertices=model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
            axis=rotation@np.linalg.svd(vertices-vertices.mean(0),full_matrices=False)[2][0]
        else:
            axis=rotation[:,np.argmax(model.geom_size[geom])]
        across=np.cross(self.front(self.microwave),axis)
        return unit(across) if np.linalg.norm(across)>1e-4 else up

    def button(self):
        return microwave_button_pose(*sim_arrays(self.env.sim), self.microwave.name)

    @staticmethod
    def front(fixture):
        from robocasa.utils.object_utils import get_pos_after_rel_offset

        return unit(get_pos_after_rel_offset(fixture, np.array([0., -1., 0.])) - fixture.pos)

    def parking(self,fixture,point):
        from robocasa.utils.env_utils import compute_robot_base_placement_pose

        position,orientation=compute_robot_base_placement_pose(self.env,fixture)
        yaw=float(orientation[2])
        facing=np.array([np.cos(yaw),np.sin(yaw),0.])
        lateral=np.array([-facing[1],facing[0]])
        adjust=np.clip(np.dot(point[:2]-np.asarray(fixture.pos)[:2],lateral),-.18,.18)
        return np.asarray(position)[:2]+adjust*lateral,facing

    def object_pose(self, name):
        data = self.env.sim.data
        body = self.env.obj_body_id[name]
        return data.body_xpos[body].copy(), data.body_xmat[body].reshape(3, 3).copy()

    def placement(self, receiver, *, item=None):
        if receiver == "bowl":
            point, _ = self.object_pose("bowl")
            lip=float(self.env.objects["bowl"].top_offset[2])
            bottom=float(self.env.objects[item or "vegetable"].bottom_offset[2])
            return point+np.array([0.,0.,lip-bottom+.012]),None
        if receiver != "microwave":
            raise ValueError(f"Unsupported receiver {receiver}")
        vertices = np.asarray(self.microwave.get_int_sites(all_points=True, relative=False)["tray"])
        point = vertices.mean(axis=0)
        point[2] = vertices[:, 2].min()-float(self.env.objects[item or "bowl"].bottom_offset[2])+.008
        return point, self.front(self.microwave)

    def grasp_point(self,item,*,direction=None,height_offset=0.):
        point, _ = self.object_pose(item)
        if item != "bowl":
            point[2] += .010
            return point

        import mujoco

        bowl = self.env.objects[item]
        direction = self.front(self.env.counter) if direction is None else unit(direction)
        radius = float(bowl.horizontal_radius)
        top, bottom = float(bowl.top_offset[2]), float(bowl.bottom_offset[2])
        point[2] += top - min(.027, .4 * (top - bottom)) + height_offset
        # The catalog radius describes the bounding box. Intersect the actual
        # collision wall from each side at the nominal Panda fingertip height.
        sim = self.env.sim
        model, data = sim.model._model, sim.data._data
        plane = point + np.array([0., 0., .004])
        reach = 1.3 * radius
        inner, outer = [], []
        for name in bowl.contact_geoms:
            geom = sim.model.geom_name2id(name)
            if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            a = mujoco.mj_rayMesh(model, data, geom, plane, direction)
            b = mujoco.mj_rayMesh(model, data, geom, plane + reach * direction, -direction)
            if a >= 0:
                inner.append(a)
            if 0 <= b <= reach:
                outer.append(reach - b)
        edge = .8 * radius
        if inner and outer:
            edge = (min(inner) + max(outer)) / 2.
        return point + edge * direction

    def grasped(self, name):
        env = self.env
        return bool(env._check_grasp(gripper=env.robots[0].gripper["right"],
                                     object_geoms=env.objects[name].contact_geoms))

    def status(self):
        from robocasa.utils import object_utils as objects

        env = self.env
        return dict(vegetable_in_bowl=bool(objects.check_obj_in_receptacle(env, "vegetable", "bowl")),
                    bowl_in_microwave=bool(objects.obj_inside_of(env, "bowl", self.microwave)),
                    door_closed=bool(self.microwave.is_closed(env=env)),
                    turned_on=bool(self.microwave.get_state()["turned_on"]),
                    official_success=bool(env._check_success()))


class PandaOSC:
    """OSC_POSE adapter backed by the live controller's action layout and scale."""

    def __init__(self, env):
        self.env = env
        self.composite = env.robots[0].composite_controller
        self.arm = self.composite.part_controllers["right"]
        self.base = self.composite.part_controllers["base"]
        self.slices = self.composite._action_split_indexes
        expected = {"right": (0, 6), "right_gripper": (6, 7), "base": (7, 10), "torso": (10, 11)}
        if any(tuple(self.slices.get(k, ())) != v for k, v in expected.items()) or len(env.action_spec[0]) != 12:
            raise ValueError(f"Unexpected PandaOmron controller layout: {self.slices}")
        if self.arm.name != "OSC_POSE" or self.arm.input_type != "delta":
            raise ValueError(f"Unsupported arm controller: {self.arm.name}/{self.arm.input_type}")

    def tcp(self):
        self.arm.update(force=True)
        return self.arm.ref_pos.copy(), self.arm.ref_ori_mat.copy()

    def move(self, position, orientation, grip):
        actual, actual_rotation = self.tcp()
        translation = np.clip(position - actual, -.04, .04)
        rotation = Rotation.from_matrix(orientation @ actual_rotation.T).as_rotvec()
        rotation = np.clip(rotation, -.25, .25)
        if self.arm.input_ref_frame == "base":
            _, base_rotation = self.composite.get_controller_base_pose("right")
            translation = base_rotation.T @ translation
            rotation = base_rotation.T @ rotation
        elif self.arm.input_ref_frame != "world":
            raise ValueError(f"Unexpected OSC frame: {self.arm.input_ref_frame}")
        low, high = self.arm.output_min, self.arm.output_max
        small, large = self.arm.input_min, self.arm.input_max
        arm = small + (np.r_[translation, rotation] - low) * (large - small) / (high - low)
        return self.composite.create_action_vector({"right": np.clip(arm, small, large),
                                                   "right_gripper": np.array([grip]), "base_mode": -1.})

    def base_pose(self):
        position, rotation = self.base.get_base_pose()
        return np.asarray(position).copy(), np.asarray(rotation).copy()

    def align(self, xy, facing, grip):
        from robosuite.utils.transform_utils import mat2euler

        position, rotation = self.base_pose()
        direction = unit(facing[:2])
        yaw = np.arctan2(direction[1], direction[0])
        yaw_error = (yaw - mat2euler(rotation)[2] + np.pi) % (2 * np.pi) - np.pi
        error = np.r_[xy - position[:2], yaw_error]
        target = np.clip(2. * error, [-.30, -.30, -.6], [.30, .30, .6])
        model = self.env.sim.model._model
        data = self.env.sim.data
        basis = np.zeros((3, 3))
        friction = np.zeros(3)
        scale = (self.base.actuator_max - self.base.actuator_min) / 2.
        for i, name in enumerate(self.base.joint_names):
            joint = self.env.sim.model.joint_name2id(name)
            axis = data.xaxis[joint]
            if model.jnt_type[joint] == 2:  # MuJoCo slide joint
                basis[:2, i] = axis[:2]
            elif model.jnt_type[joint] == 3:  # MuJoCo hinge joint
                basis[:2, i] = np.cross(axis, position - data.xanchor[joint])[:2]
                basis[2, i] = axis[2]
            else:
                raise ValueError("Expected a planar mobile base")
            actuator, = np.flatnonzero(model.actuator_trnid[:, 0] == joint)
            friction[i] = model.dof_frictionloss[model.jnt_dofadr[joint]] / model.actuator_gainprm[actuator, 0]
        velocity = np.linalg.solve(basis, target)
        active = np.abs(velocity) > .003
        actuator = np.where(active, velocity + np.sign(velocity) * (friction + .003), 0.)
        theta = mat2euler(rotation)[2] - mat2euler(self.base.init_ori)[2]
        c, s = np.cos(theta), np.sin(theta)
        frame = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
        if hasattr(self.base, "_check_forward_joint_reversed"):
            if self.base._check_forward_joint_reversed():
                frame = frame[:, [1, 0, 2]]
            else:
                frame = frame.T
        command = np.clip(np.linalg.solve(frame, actuator / scale), -.85, .85)
        return self.composite.create_action_vector({"base": command, "right_gripper": np.array([grip]),
                                                   "base_mode": 1.})


def compare_action_layout(env, recorded):
    from robocasa.utils.env_utils import convert_action

    controller = PandaOSC(env)
    native = raw_action_order(recorded)
    mapping = convert_action(native)
    ordered = np.concatenate([mapping[key] for key in ("action.base_motion", "action.control_mode",
                                                      "action.end_effector_position", "action.end_effector_rotation",
                                                      "action.gripper_close")])
    np.testing.assert_array_equal(ordered, recorded)
    assert controller.slices["right_gripper"] == (6, 7)
    return native


def proprio_from_obs(obs):
    return np.concatenate([obs[key] for key in PROPRIO]).astype(np.float32)
