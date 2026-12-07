"""Isolated RoboCasa microwave + torque-controlled robosuite Panda, in MuJoCo."""
from pathlib import Path
import importlib.util
import xml.etree.ElementTree as ET
import mujoco
import numpy as np


def vector(a):
    return " ".join(str(float(x)) for x in a)


def unit(x):
    return x/max(np.linalg.norm(x),1e-9)


class PandaMicrowave:
    def __init__(self, asset, opening, pixels=320):
        robot = Path(importlib.util.find_spec("robosuite").origin).parent/"models/assets/robots/panda"
        root = ET.parse(asset/"model.xml").getroot()
        arm = ET.parse(robot/"robot.xml").getroot()
        for document, folder in ((root,asset),(arm,robot)):
            for el in document.find("asset"):
                if "file" in el.attrib:
                    el.set("file",str((folder/el.get("file")).resolve()))
        root.find("asset").extend(list(arm.find("asset")))
        world = root.find("worldbody")
        base = arm.find("worldbody/body")
        base.set("pos","0 -0.95 -0.39"); base.set("euler","0 0 1.5707963268")
        world.append(base)
        hand = base.find(".//body[@name='right_hand']")
        ET.SubElement(hand,"geom",name="tool_shaft",type="capsule",fromto="0 0 .04 .16 0 .065",size=".009",mass=".04",rgba=".65 .65 .65 1")
        ET.SubElement(hand,"geom",name="push_pad",pos=".16 0 .065",size=".026",
                      type="sphere",mass=".06",rgba=".95 .55 .25 1",friction=".9 .01 .001")
        ET.SubElement(hand,"site",name="pad_tcp",pos=".16 0 .065",size=".002")
        root.find("actuator").extend(list(arm.find("actuator")))
        for name, eye in (("eye",[-.80,-1.30,.75]),("front_eye",[.16,-1.25,.37])):
            gaze=unit(-np.array(eye))
            right=unit(np.cross(gaze,[0,0,1.])); up=unit(np.cross(right,gaze))
            ET.SubElement(world,"camera",name=name,pos=vector(eye),xyaxes=vector(np.r_[right,up]),fovy="38")
        ET.SubElement(world,"light",pos="0 -1 1.3",dir="0 1 -1")
        self.m=m=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
        self.d=d=mujoco.MjData(m)
        self.renderer=mujoco.Renderer(m,pixels,pixels)
        self.options=mujoco.MjvOption()
        self.options.geomgroup[:]=[0,1,0,0,0,0]
        self.options.sitegroup[:]=0
        self.cam=m.camera("eye").id
        f=pixels/(2*np.tan(np.deg2rad(38)/2))
        self.K=np.array([[f,0,(pixels-1)/2],[0,f,(pixels-1)/2],[0,0,1.]])
        self.tcp=m.site("pad_tcp").id
        self.arm_joint=np.array([m.joint(f"joint{i}").id for i in range(1,8)])
        self.qa=m.jnt_qposadr[self.arm_joint];self.va=m.jnt_dofadr[self.arm_joint]
        self.ua=[m.actuator(f"torq_j{i}").id for i in range(1,8)]
        self.door=m.joint("microjoint").qposadr[0]
        self.pad=m.geom("push_pad").id
        self.base_id=m.body("base").id
        self.door_body=m.body("door").id
        self.fixture_geoms=np.where(m.geom_bodyid<self.base_id)[0]
        self.rest=np.array([0,-.5,0,-2.2,0,1.8,.78])
        d.qpos[self.qa]=self.rest
        d.qpos[self.door]=-np.deg2rad(opening)
        mujoco.mj_forward(m,d)
        self.init_tool(np.array([0,-.72,.07]))
        self.contact_steps=0
        self.nonpad_contact_steps=0

    def jac(self):
        j=np.zeros((3,self.m.nv))
        mujoco.mj_jacSite(self.m,self.d,j,None,self.tcp)
        return j[:,self.va]

    def init_tool(self,target):
        # Episode reset configures the arm in free space; subsequent motion is purely dynamic.
        m,d=self.m,self.d
        for _ in range(150):
            j=self.jac()
            err=target-d.site_xpos[self.tcp]
            if np.linalg.norm(err)<.002:
                break
            dq=j.T@np.linalg.solve(j@j.T+.003*np.eye(3),err)
            d.qpos[self.qa]=np.clip(d.qpos[self.qa]+np.clip(dq,-.08,.08),
                                    m.jnt_range[self.arm_joint,0]+.01,m.jnt_range[self.arm_joint,1]-.01)
            mujoco.mj_forward(m,d)

    def camera(self):
        r=self.renderer
        r.update_scene(self.d,camera=self.cam,scene_option=self.options)
        rgb=r.render().copy()
        r.enable_depth_rendering();depth=r.render().copy();r.disable_depth_rendering()
        r.enable_segmentation_rendering();ids=r.render().copy();r.disable_segmentation_rendering()
        mask=(ids[...,1]==int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(ids[...,0],self.fixture_geoms)
        pose=np.eye(4)
        pose[:3,:3]=self.d.cam_xmat[self.cam].reshape(3,3)@np.diag([1,-1,-1])
        pose[:3,3]=self.d.cam_xpos[self.cam]
        return rgb,depth,self.K,pose,mask

    def evaluator_door_mask(self):
        self.renderer.enable_segmentation_rendering()
        ids=self.renderer.render().copy()
        self.renderer.disable_segmentation_rendering()
        door_bodies={self.door_body}
        for body in range(self.door_body+1,self.m.nbody):
            if self.m.body_parentid[body] in door_bodies:
                door_bodies.add(body)
        geoms=np.flatnonzero(np.isin(self.m.geom_bodyid,list(door_bodies)))
        return (ids[...,1]==int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(ids[...,0],geoms)

    def execute(self,block):
        # Fixed-base, orientation-free pushing. Consume a 16 x 12 Cartesian-delta block.
        if block.shape!=(16,12) or not np.isfinite(block).all() or np.any(block[:,:5]) or np.any(block[:,8:]):
            raise ValueError("Unsupported control coordinates in fixed-base pushing block")
        m,d=self.m,self.d
        target=d.site_xpos[self.tcp].copy()
        for delta in block[:,5:8]:
            target+=delta
            for _ in range(round(.05/m.opt.timestep)):
                j=self.jac();v=d.qvel[self.va]
                f=1100*(target-d.site_xpos[self.tcp])-55*(j@v)
                tau=j.T@np.clip(f,-45,45)+d.qfrc_bias[self.va]-2*v
                d.ctrl[self.ua]=np.clip(tau,m.actuator_ctrlrange[self.ua,0],m.actuator_ctrlrange[self.ua,1])
                mujoco.mj_step(m,d)
                for contact in d.contact:
                    pair={int(contact.geom1),int(contact.geom2)}
                    if self.pad in pair and any(g in self.fixture_geoms for g in pair):
                        self.contact_steps+=1
                    elif any(g in self.fixture_geoms for g in pair) and any(g not in self.fixture_geoms for g in pair):
                        self.nonpad_contact_steps+=1

    def close(self):
        self.renderer.close()
