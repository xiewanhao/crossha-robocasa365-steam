"""RoboCasa365 demonstration replay, calibrated proposals, and native action backend."""
from dataclasses import dataclass
from collections import deque
import gzip
import importlib.util
import json
from pathlib import Path
from posixpath import normpath
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from .contracts import SKILLS, TASKS, HORIZON, compile_call
from .observation import Camera, Observation, points_from_mask

CAMERAS=("robot0_agentview_left","robot0_agentview_right","robot0_eye_in_hand")
PROPRIO=("robot0_base_pos","robot0_base_quat","robot0_base_to_eef_pos","robot0_base_to_eef_quat","robot0_gripper_qpos")


@dataclass(frozen=True)
class Proposal:
    kind: str
    owner: str


def fixed_fixture_frame(model, data, owner):
    for body in (owner, owner + "_main"):
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
        if index >= 0 and model.body_jntnum[index] == 0:
            frame = np.eye(4)
            frame[:3, :3] = data.xmat[index].reshape(3, 3)
            frame[:3, 3] = data.xpos[index]
            return frame
    return None


def microwave_button_pose(model, data, owner):
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, owner + "_start_button")
    fixed = fixed_fixture_frame(model, data, owner)
    if geom < 0 or fixed is None:
        raise ValueError(f"Missing start-button geometry or microwave frame for {owner}")
    # Button contact is made from the panel's front (negative fixture Y).
    return data.geom_xpos[geom].copy(), fixed[:3, 1].copy()


def sim_arrays(sim):
    return sim.model._model,sim.data._data


def restore_env_state(env, state):
    env.sim.set_state_from_flattened(state)
    env.sim.forward()
    if hasattr(env, "update_sites"):
        env.update_sites()
    if hasattr(env, "update_state"):
        env.update_state()


def world_from_base(state):
    pose=np.eye(4)
    pose[:3,:3]=Rotation.from_quat(state[3:7]).as_matrix()
    pose[:3,3]=state[:3]
    return pose


class Rig:
    def __init__(self,model,data,proposals,size=224,cameras=CAMERAS,*,label_button_proxy=True):
        self.model,self.data,self.size=model,data,size
        self.proposals=proposals
        self.cameras=[c for c in cameras if mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_CAMERA,c)>=0]
        if not self.cameras:
            raise ValueError("None of the calibrated cameras are present in the model")
        # Released MJCF scenes can have a 480px offscreen buffer even when a
        # later experiment requests 512px RGB-D or above.
        model.vis.global_.offheight=max(model.vis.global_.offheight,size)
        model.vis.global_.offwidth=max(model.vis.global_.offwidth,size)
        self.render=mujoco.Renderer(model,height=size,width=size)
        # Multisampling blends adjacent segmentation IDs on silhouette edges.
        # Keep the demonstration's original sampling for the RGB-D pass.
        offsamples=model.vis.quality.offsamples
        model.vis.quality.offsamples=0
        try:
            self.label_render=mujoco.Renderer(model,height=size,width=size)
        except BaseException:
            self.render.close()
            raise
        finally:
            model.vis.quality.offsamples=offsamples
        self.label_render.enable_segmentation_rendering()
        self.options=mujoco.MjvOption()
        self.options.geomgroup[:]=[0,1,0,0,0,0]
        self.options.sitegroup[:]=0
        geom_names=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,i) or "" for i in range(model.ngeom)]
        body_names=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,i) or "" for i in range(model.nbody)]
        button_names={info.owner+"_start_button" for info in proposals.values() if info.kind=="button"} if label_button_proxy else set()
        self.button_geoms=np.array([i for i,name in enumerate(geom_names) if name in button_names],np.int64)
        self.geom={}
        for name,info in proposals.items():
            self.geom[name]=np.array([i for i,g in enumerate(geom_names)
                                     if g.startswith(info.owner+"_") or body_names[model.geom_bodyid[i]].startswith(info.owner+"_")
                                     or body_names[model.geom_bodyid[i]]==info.owner],np.int64)

    def frame(self,tick,state,events=frozenset(),calibrated_frames=None,history=None):
        views=[]
        for name in self.cameras:
            r=self.render
            r.update_scene(self.data,camera=name,scene_option=self.options)
            rgb=r.render().copy()
            r.enable_depth_rendering()
            depth=r.render().copy()
            r.disable_depth_rendering()
            labels=self.label_render
            labels.update_scene(self.data,camera=name,scene_option=self.options)
            whole_seg=labels.render()
            seg=whole_seg
            # The button proxy contributes to supervision masks only.
            buttons=self.button_geoms
            if len(buttons):
                groups=self.model.geom_group[buttons]
                alpha=self.model.geom_rgba[buttons,3]
                try:
                    self.model.geom_group[buttons]=1
                    self.model.geom_rgba[buttons,3]=1
                    labels.update_scene(self.data,camera=name,scene_option=self.options)
                    seg=labels.render()
                finally:
                    self.model.geom_group[buttons]=groups
                    self.model.geom_rgba[buttons,3]=alpha
            geom=(whole_seg[...,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
            masks={}
            shared={}
            for key,ids in self.geom.items():
                mask=shared.get(self.proposals[key].owner)
                if mask is None:
                    mask=geom&np.isin(whole_seg[...,0],ids)
                    shared[self.proposals[key].owner]=mask
                if mask.sum()>=40:
                    masks[key]=mask
            c=self.model.camera(name).id
            f=self.size/(2*np.tan(np.deg2rad(self.model.cam_fovy[c])/2))
            K=np.array([[f,0,(self.size-1)/2],[0,f,(self.size-1)/2],[0,0,1.]])
            pose=np.eye(4)
            pose[:3,:3]=self.data.cam_xmat[c].reshape(3,3)@np.diag([1,-1,-1])
            pose[:3,3]=self.data.cam_xpos[c]
            views.append(Camera(name,rgb,depth,K,pose,masks,seg))
        return Observation(tick,tuple(views),world_from_base(state),state,
                           {k:v.kind for k,v in self.proposals.items()},events=events,calibrated_frames=calibrated_frames or {},proprio_window=history)

    def close(self):
        self.label_render.close()
        self.render.close()


def raw_action_order(packet):
    # Official LeRobot -> native HDF5 actuator order, cf. reorder_lerobot_action.
    return np.r_[packet[5:12],packet[:5]]


class RoboCasaBackend:
    action_space="robocasa_normalized"

    def __init__(self,env,task,size,*,oracle_status=False,sim_part_mask=False,initial_obs=None):
        self.env,self.task=env,task
        self.obs=env.reset() if initial_obs is None else initial_obs
        self.env_meta=env.get_ep_meta()
        self.primary,_=proposals_from_meta(self.env_meta,task)
        self.proposals=with_distractors(self.primary,self.env_meta)
        self.tick=0
        prop=self.state()
        self.history=deque((prop.copy() for _ in range(8)),maxlen=8)
        model,data=sim_arrays(env.sim)
        self.rig=Rig(model,data,self.proposals,size=size,label_button_proxy=False)
        self.oracle_status=oracle_status
        self.sim_part_mask=sim_part_mask
        self.success=False
        self.done=False
        self.last_gripper=0.
        self.last_tcp_path=[]
        self.fixed={}
        for name,proposal in self.proposals.items():
            if proposal.kind!="door":
                continue
            frame=fixed_fixture_frame(model,data,proposal.owner)
            if frame is not None:
                self.fixed[name]=frame

    def joint_target(self,skill):
        if skill not in ("open_door","open_drawer"):
            return SKILLS[skill].target
        ref=target_proposal(self.primary,skill)
        jid=joint_for(self.rig.model,self.proposals[ref].owner,"door" if skill=="open_door" else "drawer")
        return float(np.max(np.abs(self.rig.model.jnt_range[jid]))*.99)

    def state(self):
        return np.concatenate([self.obs[k] for k in PROPRIO]).astype(np.float32)

    def observe(self):
        state=self.state()
        events=set()
        microwave=getattr(self.env,"microwave",None)
        if (microwave is not None and microwave.get_state()["turned_on"]
                and microwave.gripper_button_far(self.env,button="start_button")):
            events.add(f"press_start:{microwave.name}:button")
        # The official object-in-receptacle predicate is optional privileged feedback.
        if self.oracle_status and self.task=="SteamInMicrowave":
            from robocasa.utils import object_utils as ou
            if ou.check_obj_in_receptacle(self.env,"vegetable","bowl"):
                events.add("place_in_microwave:vegetable:bowl:receptacle")
            if ou.obj_inside_of(self.env,"bowl",microwave):
                events.add(f"place_in_microwave:bowl:{microwave.name}:receptacle")
        elif self.oracle_status and self.task=="PickPlaceCounterToMicrowave" and self.success:
            events.update(f"place_in_microwave:{k}" for k,p in self.proposals.items() if p.kind=="object")
        obs=self.rig.frame(self.tick,state,frozenset(events),self.fixed,np.stack(self.history))
        if self.sim_part_mask:
            for key,info in self.primary.items():
                cloud=labeled_points(self.rig.model,self.rig.data,info,key,obs.cameras)
                if cloud is not None:
                    obs.part_mask_fallback[key]=cloud
        self.tick+=1
        return obs

    def execute(self,block):
        self.execute_native(raw_action_order(row) for row in block)

    def execute_native(self,block):
        self.last_tcp_path=[]
        for action in block:
            if self.done or self.success:
                break
            self.obs,_,self.done,_=self.env.step(action)
            state=self.state()
            self.history.append(state)
            self.last_tcp_path.append(state[7:14].copy())
            self.last_gripper=float(action[6])
            self.success=bool(self.env._check_success())
            self.done=bool(self.done or self.env.timestep>=self.env.horizon)

    def hold(self,steps):
        action=np.zeros(12,np.float32)
        action[6]=self.last_gripper
        action[11]=-1.
        self.execute_native(action for _ in range(steps))

    def close(self):
        self.rig.close()
        self.env.close()


def target_proposal(proposals,skill):
    kind=SKILLS[skill].roles[0][1]
    targets=[k for k,v in proposals.items() if v.kind==kind]
    if len(targets)!=1:
        raise ValueError(f"Expected one annotated target of kind {kind}, got {targets}")
    return targets[0]


def proposals_from_meta(meta,task):
    skill=TASKS.get(task)
    # These are whole object proposals with stable metadata IDs. Component 4 still segments parts.
    refs=dict(meta.get("fixture_refs",{}))
    fixture_info=meta.get("fixtures",{})
    if task in ("OpenDrawer","CloseDrawer"):
        drawer=refs.get("drawer") or refs.get("fxtr")
        if not drawer:
            raise ValueError("Drawer task metadata lacks a drawer reference")
        return {drawer+":drawer":Proposal("drawer",drawer)},None
    microwave=refs.get("microwave")
    if not microwave:
        microwave=next((v for v in refs.values() if "microwave" in v.lower()),None)
    if not microwave:
        found=[name for name,desc in fixture_info.items() if desc.get("cls")=="Microwave"]
        if len(found)==1:
            microwave=found[0]
    if not microwave:
        raise ValueError("No microwave reference in scene metadata")
    res={}
    if task=="SteamInMicrowave" or skill in ("open_door","close_door"):
        res[microwave+":door"]=Proposal("door",microwave)
    if task=="SteamInMicrowave" or skill=="press_start":
        res[microwave+":button"]=Proposal("button",microwave)
    if task=="SteamInMicrowave" or skill=="place_in_microwave":
        res[microwave+":receptacle"]=Proposal("receptacle",microwave)
        objects=[x for x in meta.get("object_cfgs",()) if not x["name"].startswith("distr")]
        if task=="SteamInMicrowave":
            names={o["name"] for o in objects}
            if not {"vegetable","bowl"}<=names:
                raise ValueError(f"Incomplete SteamInMicrowave objects: {sorted(names)}")
            res.update(vegetable=Proposal("object","vegetable"),bowl=Proposal("object","bowl"))
            res["bowl:receptacle"]=Proposal("receptacle","bowl")
            return res,microwave
        primary=next((o for o in objects if o["name"] in ("obj","bowl","food")),None)
        if primary is None and len(objects)==1:
            primary=objects[0]
        if primary is None:
            raise ValueError("Place task metadata lacks a unique learner target")
        name=primary["name"]
        res[name]=Proposal("object",name)
    return res,microwave



def with_distractors(targets,meta,limit=2):
    candidates=dict(targets)
    for kind in {p.kind for p in targets.values()}:
        existing={p.owner for p in targets.values() if p.kind==kind}
        if kind=="object":
            extras=[o["name"] for o in meta.get("object_cfgs",[]) if o["name"] not in existing]
        else:
            cls="Drawer" if kind=="drawer" else "Microwave"
            extras=[k for k,v in meta.get("fixtures",{}).items()
                    if k not in existing and v.get("cls")==cls]
        for name in extras[:limit]:
            candidates[f"{name}:{kind}"]=Proposal(kind,name)
    return candidates

def joint_for(model,owner,kind):
    t=mujoco.mjtJoint.mjJNT_HINGE if kind=="door" else mujoco.mjtJoint.mjJNT_SLIDE
    found=[]
    for j in range(model.njnt):
        name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,j) or ""
        if name.startswith(owner+"_") and model.jnt_type[j]==t and model.jnt_limited[j]:
            found.append(j)
    if not found:
        raise ValueError(f"No articulated joint for {owner}/{kind}")
    return max(found,key=lambda j:np.ptp(model.jnt_range[j]))


def matching_geom(model,owner,keyword):
    names=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,i) or "" for i in range(model.ngeom)]
    ids=[i for i,n in enumerate(names) if n.startswith(owner+"_") and keyword in n.lower()]
    return next((i for i in ids if model.geom_group[i]==1),ids[0] if ids else None)


def object_center(model,data,name):
    bodies=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,i) or "" for i in range(model.nbody)]
    match=next((i for i,label in enumerate(bodies) if label==name or label==name+"_main"),None)
    if match is None:
        raise ValueError(f"Object body {name} missing from demonstration")
    return data.xpos[match].copy()


def resolve_xml(raw,meta,casa_assets,suite_assets):
    root=ET.fromstring(raw)
    missing=[]
    for element in root.findall(".//*[@file]"):
        name=element.attrib["file"]
        if "/robocasa/models/assets/" in name:
            file=casa_assets/normpath(name.split("/robocasa/models/assets/",1)[1])
        elif "/robosuite/models/assets/" in name:
            file=suite_assets/normpath(name.split("/robosuite/models/assets/",1)[1])
        else:
            file=Path(name)
        if not file.is_file():
            missing.append(str(file))
        element.set("file",str(file.resolve()))
    if missing:
        raise FileNotFoundError(f"Missing {len(set(missing))} source assets: "+", ".join(sorted(set(missing))[:5]))
    compiler=root.find("compiler")
    if compiler is not None:
        for key in ("meshdir","texturedir","assetdir","strippath"):
            compiler.attrib.pop(key,None)
    existing={c.get("name") for c in root.findall(".//camera")}
    bodies={b.get("name"):b for b in root.findall(".//body")}
    for name,cam in meta.get("cam_configs",{}).items():
        if name in existing or name not in CAMERAS:
            continue
        parent=bodies.get(cam.get("parent_body"))
        if parent is None:
            continue
        attrs={k:str(v) for k,v in cam.get("camera_attribs",{}).items()}
        attrs.update(name=name,pos=" ".join(map(str,cam["pos"])),quat=" ".join(map(str,cam["quat"])))
        ET.SubElement(parent,"camera",attrs)
    return ET.tostring(root,encoding="unicode")


def reset_demo(model,data,flat):
    need=1+model.nq+model.nv+model.na
    if len(flat)!=need:
        raise ValueError(f"State shape mismatch; MuJoCo model expects {need}, observed {len(flat)}")
    data.time=flat[0]
    data.qpos[:]=flat[1:1+model.nq]
    data.qvel[:]=flat[1+model.nq:1+model.nq+model.nv]
    if model.na:
        data.act[:]=flat[-model.na:]
    mujoco.mj_forward(model,data)


def native_labels(skill,model,data,proposal,points,episode_goal=None):
    if skill in ("open_door","close_door","open_drawer","close_drawer"):
        j=joint_for(model,proposal.owner,proposal.kind)
        low,high=model.jnt_range[j]
        sign=-1. if low<0 and abs(low)>abs(high) else 1.
        q=data.qpos[model.jnt_qposadr[j]]
        anchor=data.xanchor[j].copy()
        axis=data.xaxis[j].copy()*sign
        handle=matching_geom(model,proposal.owner,"handle")
        if handle is not None:
            center=data.geom_xpos[handle].copy()
        else:
            distance=np.linalg.norm(np.cross(points-anchor,axis),axis=-1)
            center=np.median(points[distance>=np.quantile(distance,.80)],axis=0)
        return dict(coordinate=np.clip(sign*q,0,np.max(np.abs(model.jnt_range[j]))),axis=axis,pivot=anchor,contact=center)
    if skill=="press_start":
        location,axis=microwave_button_pose(model,data,proposal.owner)
        return {"contact":location,"axis":axis}
    return dict(contact=object_center(model,data,proposal.owner),goal_point=episode_goal)


def labeled_points(model,data,proposal,key,views):
    """Recover verified visible points for training-only bootstrap supervision."""
    points=[]
    if proposal.kind in ("door","drawer"):
        j=joint_for(model,proposal.owner,proposal.kind)
        body={int(model.jnt_bodyid[j])}
        for i in range(1,model.nbody):
            if model.body_parentid[i] in body:
                body.add(i)
        geoms=np.flatnonzero(np.isin(model.geom_bodyid,list(body))& (model.geom_group==1))
        for view in views:
            seg=view.segmentation
            mask=(seg[...,1]==int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[...,0],geoms)
            points.append(points_from_mask(view,mask))
    elif proposal.kind=="button":
        geom=matching_geom(model,proposal.owner,"start_button")
        if geom is not None:
            center=data.geom_xpos[geom]
            for view in views:
                if key not in view.masks:
                    continue
                cloud=points_from_mask(view,view.masks[key])
                points.append(cloud[np.linalg.norm(cloud-center,axis=1)<.034])
    if not points or sum(map(len,points))<24:
        return None
    return np.concatenate(points,axis=0)


def prepare_episode(table,extras,task,asset_root,perception,destination,*,stride=8,size=224,annotation_fallback=False):
    import pyarrow.parquet as pq
    from .data import pack_frame, write_episode
    tab=pq.read_table(table,columns=["observation.state","action","frame_index"])
    prop=np.array(tab["observation.state"].to_pylist(),np.float32)
    action=np.array(tab["action"].to_pylist(),np.float32)
    if prop.shape!=(len(action),16) or action.shape!=(len(prop),12) or not np.array_equal(tab["frame_index"].to_numpy(),np.arange(len(prop))):
        raise ValueError(f"Unexpected RoboCasa schema: {table}")
    with np.load(extras/"states.npz",allow_pickle=False) as d:
        flat=d["states"]
    if len(flat)!=len(prop):
        raise ValueError("Simulator states and demonstration rows are misaligned")
    meta=json.loads((extras/"ep_meta.json").read_text())
    suite=Path(importlib.util.find_spec("robosuite").origin).parent/"models/assets"
    with gzip.open(extras/"model.xml.gz","rt") as raw:
        xml=resolve_xml(raw.read(),meta,asset_root,suite)
    model=mujoco.MjModel.from_xml_string(xml)
    data=mujoco.MjData(model)
    proposals,_=proposals_from_meta(meta,task)
    skill=TASKS[task]
    main_key=target_proposal(proposals,skill)
    spec=SKILLS[skill]
    target=spec.target
    if skill.startswith("open_"):
        joint=joint_for(model,proposals[main_key].owner,proposals[main_key].kind)
        target=np.max(np.abs(model.jnt_range[joint]))*.99
    goal=None
    if skill=="place_in_microwave":
        reset_demo(model,data,flat[-1])
        goal=object_center(model,data,proposals[main_key].owner)
    rig=Rig(model,data,with_distractors(proposals,meta),size)
    rows,missed,fallbacks=[],0,0
    perception.reset()
    try:
        for tick in range(0,len(action),stride):
            reset_demo(model,data,flat[tick])
            packet=rig.frame(tick//stride,prop[tick])
            if annotation_fallback:
                cloud=labeled_points(model,data,proposals[main_key],main_key,packet.cameras)
                if cloud is not None:
                    packet.part_mask_fallback[main_key]=cloud
            snap=perception.update(packet)
            candidates=[p for p in snap.parts.values() if p.proposal==main_key]
            for candidate in candidates:
                if candidate.source=="sim_part_mask":
                    candidate.source="sim_supervision"
                    fallbacks+=1
            if not candidates or any(not any(p.kind==kind and p.proposal in proposals for p in snap.parts.values()) for _,kind in spec.roles):
                missed+=1
                continue
            first=max(candidates,key=lambda p:len(p.points))
            labels=native_labels(skill,model,data,proposals[main_key],first.points,goal)
            part=min(candidates,key=lambda p:np.min(np.linalg.norm(p.points-labels["contact"],axis=-1)))
            binds={spec.roles[0][0]:part.uid}
            for role,kind in spec.roles[1:]:
                options=[p for p in snap.parts.values() if p.kind==kind and p.proposal in proposals]
                binds[role]=max(options,key=lambda p:len(p.points)).uid
            inv=compile_call(skill,binds,{u:p.kind for u,p in snap.parts.items()},target=target)
            # Preserve the official proprioception cadence, not the image sampling stride.
            snap.proprio=prop[np.maximum(0,np.arange(tick-7,tick+1))]
            count=min(HORIZON,len(action)-tick)
            block=np.zeros((HORIZON,12),np.float32)
            block[:count]=action[tick:tick+count]
            rows.append(pack_frame(snap,inv,labels,block,np.arange(HORIZON)<count))
    finally:
        rig.close()
    if not rows:
        return dict(windows=0,missed=missed,annotation_fallbacks=fallbacks,source=str(table))
    write_episode(destination,rows,skill=skill,layout=str(meta["layout_id"]),instruction=meta["lang"],
                  space=RoboCasaBackend.action_space,source=str(table))
    return dict(windows=len(rows),missed=missed,annotation_fallbacks=fallbacks,source=str(table))
