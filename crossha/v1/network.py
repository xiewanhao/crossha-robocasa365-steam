"""Trainable V1: candidate binding, PEN-style part tokens, Bridge Attention, and L1 action head."""
import json
import math
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..articulation.attention import BridgeBlock
from ..backbone import FrozenPolicy
from .contracts import ACTION_WIDTH, FIELD_NAMES, FIELD_WIDTH, HORIZON, KINDS, SKILLS

SKILL_NAMES = tuple(SKILLS)
ROLES = ("part","object","receptacle")
REF_WIDTH = 10


@dataclass
class Prefix:
    tokens: torch.Tensor
    summary: torch.Tensor
    input_ids: torch.Tensor | None = None
    past_key_values: object | None = None
    pos_max: int | None = None
    rope_deltas: torch.Tensor | None = None


def append_text_tokens(model, prefill, full_input_ids, mask):
    start=prefill.input_ids.shape[-1]
    end=full_input_ids.shape[-1]
    if end<=start or not torch.equal(full_input_ids[:,:start],prefill.input_ids):
        return None
    suffix=full_input_ids[:,start:]
    for name in ("vision_start_token_id","image_token_id","video_token_id"):
        if (suffix==getattr(model.config,name)).any():
            raise ValueError("A cached invocation may append text tokens only")
    seq=torch.arange(start,end,device=suffix.device)
    positions=(seq-start+prefill.pos_max+1).view(1,1,-1).expand(3,suffix.shape[0],-1)
    output=model(input_ids=suffix,attention_mask=mask,position_ids=positions,cache_position=seq,
                 past_key_values=prefill.past_key_values,use_cache=True,output_hidden_states=True)
    hidden=torch.cat((prefill.tokens,output.hidden_states[-2][0].float()),dim=0)
    return Prefix(hidden,hidden.mean(0),full_input_ids,output.past_key_values,
                  int(positions.max()),prefill.rope_deltas)


class Backbone:
    def __init__(self, checkpoint, device):
        self.policy = FrozenPolicy.load(checkpoint, "", device=device)
        self.width = self.policy.model.config.hidden_size
        self.device = device

    @torch.no_grad()
    def encode(self, task, images, summary, progress=(), invocation=None, *, capture=False, prefill=None):
        p,m = self.policy.processor,self.policy.model
        text = json.dumps({"task":task,"visible":summary,"progress":list(progress)},ensure_ascii=False)
        payload = [{"type":"text","text":text}] + [{"type":"image"} for _ in images]
        messages = [{"role":"user","content":payload}]
        if invocation is not None:
            call = dict(skill=invocation.skill, bindings=invocation.bindings, target=invocation.target)
            messages.append({"role":"assistant","content":[{"type":"text","text":json.dumps(call,ensure_ascii=False)}]})
        prompt = p.apply_chat_template(messages,tokenize=False,add_generation_prompt=invocation is None)
        batch=p(text=[prompt],images=list(images),return_tensors="pt").to(m.device)
        if prefill is not None:
            result=append_text_tokens(m,prefill,batch.input_ids,batch.attention_mask)
            if result is not None:
                return result
        if not capture:
            hidden=m(**batch,output_hidden_states=True,use_cache=False).hidden_states[-2][0].float()
            return Prefix(hidden,hidden.mean(0))
        positions,deltas=m.get_rope_index(batch.input_ids,batch.get("image_grid_thw"),
                                          batch.get("video_grid_thw"),batch.attention_mask)
        output=m(**batch,position_ids=positions,output_hidden_states=True,use_cache=True)
        hidden=output.hidden_states[-2][0].float()
        return Prefix(hidden,hidden.mean(0),batch.input_ids,output.past_key_values,int(positions.max()),deltas)


class PointEncoder(nn.Module):
    """Pool local neighborhoods and preserve a separate TCP-conditioned readout."""
    def __init__(self,width):
        super().__init__()
        self.embed=nn.Sequential(nn.Linear(6,width),nn.LayerNorm(width),nn.GELU(),nn.Linear(width,width))
        self.pose=nn.Linear(12,width)
        self.kind=nn.Embedding(len(KINDS),width)
        self.tcp=nn.Sequential(nn.Linear(3,width),nn.GELU(),nn.Linear(width,width))
        self.read=nn.MultiheadAttention(width,4,batch_first=True)

    def forward(self,xyz,pose,kind):
        # Eight anchors spread over independently sampled point positions.
        anchors=xyz[...,::16,:]
        distance=(anchors.unsqueeze(-2)-xyz.unsqueeze(-3)).square().sum(-1)
        idx=distance.topk(16,dim=-1,largest=False).indices
        all_points=xyz.unsqueeze(-3).expand(*idx.shape[:-1],xyz.shape[-2],3)
        group=all_points.gather(-2,idx.unsqueeze(-1).expand(*idx.shape,3))
        local=anchors.unsqueeze(-2).expand_as(group)
        tokens=self.embed(torch.cat((group-local,group),-1)).amax(-2)
        frame=self.pose(pose[...,:3,:].flatten(-2))
        return tokens+frame.unsqueeze(-2)+self.kind(kind).unsqueeze(-2)

    def tcp_context(self,tcp,tokens):
        query=self.tcp(tcp).unsqueeze(1)
        return self.read(query,tokens,tokens,need_weights=False)[0][:,0]


class Network(nn.Module):
    def __init__(self,context_width,width=96,*,ca1=True):
        super().__init__()
        self.context_width,self.width,self.ca1=context_width,width,ca1
        self.pen=PointEncoder(width)
        self.body=nn.Sequential(nn.Linear(8*16,width),nn.LayerNorm(width),nn.GELU(),nn.Linear(width,width))
        self.i1=nn.Linear(context_width,width)
        self.selector_parts=nn.Sequential(nn.Linear(18+len(KINDS),width),nn.LayerNorm(width),nn.GELU(),nn.Linear(width,width))
        self.selector_body=nn.Sequential(nn.Linear(16,width),nn.LayerNorm(width),nn.GELU())
        self.selector_skill=nn.Embedding(len(SKILLS),width)
        self.skill=nn.Embedding(len(SKILLS),width)
        self.role=nn.Embedding(len(ROLES),width)
        self.binding=nn.Linear(width,width)
        self.select_head=nn.Sequential(nn.Linear(2*width,width),nn.GELU(),nn.Linear(width,len(SKILLS)))
        self.i4=nn.Linear(context_width,width)
        self.queries=nn.Embedding(len(FIELD_NAMES),width)
        self.goal=nn.Linear(2,width)
        self.bridge=nn.ModuleList(BridgeBlock(width) for _ in range(2))
        self.readout=nn.Linear(width,4)
        self.repair=nn.Sequential(nn.Linear(3,32),nn.GELU(),nn.Linear(32,2))
        self.action=nn.Sequential(nn.Linear(REF_WIDTH+3*width,2*width),nn.LayerNorm(2*width),
                                  nn.GELU(),nn.Linear(2*width,ACTION_WIDTH))

    def encode_geometry(self,points,poses,kinds,history):
        return self.pen(points,poses,kinds), self.body(history.flatten(1))

    def select(self,i1,points,poses,kinds,history,skill_index=None):
        shape=torch.cat((points.mean(-2),points.std(-2),poses[...,:3,:].flatten(-2)),dim=-1)
        candidates=self.selector_parts(torch.cat((shape,F.one_hot(kinds,len(KINDS)).to(shape.dtype)),dim=-1))
        body=self.selector_body(history[:,-1])
        source=self.i1(i1)
        logits=self.select_head(torch.cat((source,body),-1))
        chosen=logits.argmax(-1) if skill_index is None else skill_index
        features=source[:,None]+self.selector_skill(chosen)[:,None]+self.role.weight[None]
        keys=self.binding(candidates)
        binding=torch.einsum("brd,bkd->brk",features,keys)/math.sqrt(self.width)
        return logits,binding

    def fields(self,tokens,body,i4,skill,bindings,goal,requests=None,i4_mask=None):
        spec=SKILLS[skill]
        requests=spec.requests if requests is None else requests
        request_ids=torch.tensor([FIELD_NAMES.index(f) for f,_ in requests],device=tokens.device)
        goal=goal.reshape(-1,2)
        query=self.queries(request_ids)[None]+self.skill.weight[SKILL_NAMES.index(skill)]+self.goal(goal)[:,None]
        # Each query reads only the role declared for that field and the robot state.
        role_idx=torch.tensor([ROLES.index(role) for _,role in requests],device=tokens.device)
        bound=bindings[:,role_idx]
        parts=tokens[torch.arange(len(tokens),device=tokens.device)[:,None],bound]
        parts=torch.cat((parts,body[:,None,None].expand(-1,len(requests),1,-1)),dim=2)
        context=self.i4(i4)
        for layer in self.bridge:
            a=(layer.ca1(query,context,context,key_padding_mask=i4_mask,need_weights=False)[0]*layer.gate.tanh()
               if self.ca1 else torch.zeros_like(query))
            flat=parts.flatten(0,1)
            g=layer.ca2(query.flatten(0,1)[:,None],flat,flat,need_weights=False)[0].reshape_as(query)
            s=layer.sa(query,query,query,need_weights=False)[0]
            query=layer.norm(query+layer.mix(torch.cat((a,g,s),-1)))
        y=self.readout(query)
        fields={}
        for i,(kind,_) in enumerate(requests):
            vec=y[:,i,:FIELD_WIDTH[kind]]
            if kind=="axis":
                vec=F.normalize(vec,dim=-1)
            elif kind=="coordinate":
                vec=vec*spec.scale
            fields[kind]=(vec,y[:,i,3:4].clamp(-6,4))
        return fields

    def correct(self,estimate,evidence,logvar,skill):
        scale=SKILLS[skill].repair_limit
        x=torch.cat((estimate/SKILLS[skill].scale,(evidence-estimate)/scale,logvar),-1)
        y=self.repair(x)
        return scale*y[:,:1].tanh(),scale*F.softplus(y[:,1:2])

    def actions(self,reference,body,tokens,bindings,skill,tcp):
        cols=[ROLES.index(r) for r,_ in SKILLS[skill].roles]
        selected=bindings[:,cols]
        mem=tokens[torch.arange(len(tokens),device=tokens.device)[:,None],selected].flatten(1,2)
        visual=self.pen.tcp_context(tcp,mem)
        emb=self.skill.weight[SKILL_NAMES.index(skill)].expand(len(body),-1)
        features=torch.cat((body,visual,emb),-1)[:,None].expand(-1,HORIZON,-1)
        return self.action(torch.cat((reference,features),-1))


def to_base(x, trans, *, direction=False):
    value=torch.einsum("bij,bj->bi",trans[:,:3,:3],x)
    return value if direction else value+trans[:,:3,3]


def wrist_delta(quaternion, direction, *, keep_roll=False):
    orientation=F.normalize(quaternion,dim=-1)
    xyz,scalar=orientation[:,:3],orientation[:,3:4]
    up=direction.new_tensor([0.,0.,1.]).expand_as(direction)
    x=direction.new_tensor([1.,0.,0.]).expand_as(direction)

    def rotate(vector):
        twice=2.*torch.cross(xyz,vector,dim=-1)
        return vector+scalar*twice+torch.cross(xyz,twice,dim=-1)

    current_z=rotate(up)
    current_x=rotate(x)
    goal_z=F.normalize(direction,dim=-1)
    cross=torch.cross(current_z,goal_z,dim=-1)
    sine=cross.norm(dim=-1,keepdim=True)
    dot=(current_z*goal_z).sum(-1,keepdim=True)
    bend=torch.atan2(sine,dot)
    bend_axis=torch.where((dot<0.) & (sine<1e-6),current_x,
                          F.normalize(cross,dim=-1))
    bend_rotation=bend_axis*bend.clamp_max(.4)
    if keep_roll:
        return bend_rotation,bend<.16
    lateral=up-(up*goal_z).sum(-1,keepdim=True)*goal_z
    lateral=torch.where((current_x*lateral).sum(-1,keepdim=True)>=0.,lateral,-lateral)
    projected=current_x-(current_x*goal_z).sum(-1,keepdim=True)*goal_z
    roll=torch.atan2((torch.cross(projected,lateral,dim=-1)*goal_z).sum(-1,keepdim=True),
                     (projected*lateral).sum(-1,keepdim=True))
    rotation=torch.where(bend>.09,bend_rotation,goal_z*roll.clamp(-.4,.4))
    return rotation,(bend<.16)&(roll.abs()<.18)


def close_door_approach(fields, pose, history, front, anchor, stage):
    tcp=history[:,-1,7:10]
    handle=to_base(fields["contact"][0],pose)
    pivot=to_base(fields["pivot"][0],pose)
    axis=to_base(fields["axis"][0],pose,direction=True)
    up=tcp.new_tensor([0.,0.,1.])
    clear=anchor+(((handle-anchor)*front).sum(-1,keepdim=True)+.095).clamp_min(0.)*front
    clear=torch.cat((clear[:,:2],torch.maximum(clear[:,2:3],pivot[:,2:3]-.08)),dim=-1)
    radial=.72*(handle-pivot)-.06*up
    tangent=-F.normalize(torch.cross(axis,radial,dim=-1),dim=-1)
    before=pivot+radial-.065*tangent
    around=clear+((before-clear)*tangent).sum(-1,keepdim=True)*tangent
    low=pivot[:,2:3]-.23
    around=torch.cat((around[:,:2],low),dim=-1)
    below=torch.cat((before[:,:2],low),dim=-1)
    waypoints=(clear,around,below,before)
    tolerance=(.044,.034,.039,.040)
    while stage<len(waypoints):
        direction=-front if stage==0 else .70*tangent-.72*front
        rotation,_=wrist_delta(history[:,-1,10:14],direction)
        delta=waypoints[stage]-tcp
        distance=delta.norm(dim=-1,keepdim=True)
        if bool(distance<=tolerance[stage]):
            stage+=1
            continue
        delta=delta*(.09/distance.clamp_min(.09))
        t=torch.linspace(1/HORIZON,1,HORIZON,device=tcp.device,dtype=tcp.dtype)[None,:,None]
        path=tcp[:,None]+t*delta[:,None]
        grip=tcp.new_full((1,HORIZON,1),-1.)
        return torch.cat((path,path-tcp[:,None],rotation[:,None]*t,grip),dim=-1),stage
    return None,stage


def reference_trajectory(skill, invocation_target, fields, poses, bindings, history, *, holding=None, lift_height=None,
                         rim_grasp=None, rim_retry_angle=None, placement_front=None):
    spec=SKILLS[skill]
    tcp=history[:,-1,7:10]
    batch=torch.arange(len(tcp),device=tcp.device)
    physical={}
    for field,role in spec.requests:
        local=fields[field][0]
        pose=poses[batch,bindings[:,ROLES.index(role)]]
        physical[field]=local if field=="coordinate" else to_base(local,pose,direction=field=="axis")
    p=physical["contact"]
    scale=torch.as_tensor(invocation_target,device=tcp.device,dtype=tcp.dtype).reshape(-1,1)
    scale=scale.expand(len(tcp),1)
    t=torch.linspace(1/HORIZON,1,HORIZON,device=tcp.device,dtype=tcp.dtype)[None,:,None]
    # Motion templates are shared by training and inference.
    rotation=torch.zeros_like(p)
    desired=torch.zeros_like(scale)
    grip=torch.zeros_like(scale)
    if "coordinate" in physical:
        remaining=scale-physical["coordinate"]
        limit=math.radians(15) if "pivot" in physical else .04
        desired=remaining.clamp(-limit,limit)
        v=physical["axis"]
        if "pivot" in physical:
            if skill=="close_door":
                up=p.new_tensor([0.,0.,1.])
                p=physical["pivot"]+.72*(p-physical["pivot"])-.06*up
            radial=p-physical["pivot"]
            rotation=v*desired
            theta=desired*t[:,:,0]
            vv=v[:,None]
            r=radial[:,None]
            along=(r*vv).sum(-1,keepdim=True)*vv
            path=physical["pivot"][:,None]+along+(r-along)*theta.cos().unsqueeze(-1)+torch.cross(vv.expand_as(r),r,dim=-1)*theta.sin().unsqueeze(-1)
        else:
            path=p[:,None]+t*(v*desired)[:,None]
        near_limit=.04 if skill=="close_door" else .10
        distance=torch.linalg.vector_norm(p-tcp,dim=-1,keepdim=True)
        near=(distance<near_limit).unsqueeze(1)
        # Interpolate from the current tool toward the contact before following the part.
        approach=p-tcp
        if skill=="close_door":
            path=path+(1.-t)*(tcp-p)[:,None]
            approach=approach*(.09/distance.clamp_min(.09))
            rotation=torch.where(near[:,0],rotation,0.)
        path=torch.where(near,path,tcp[:,None]+t*approach[:,None])
        grip=(near[:,0].float()*2-1) if skill!="close_door" else grip-1
    elif skill=="press_start":
        axis=physical["axis"]
        up=p.new_tensor([0.,0.,1.])
        rotation,aligned=wrist_delta(history[:,-1,10:14],axis+.30*up)
        contact=p+.015*up
        end=contact+(scale+.011)*axis
        approach=contact-torch.where(aligned,.035,.082)*axis
        depth=((tcp-contact)*axis).sum(-1,keepdim=True)
        lateral=(tcp-contact)-depth*axis
        near=(depth>-.050)&(lateral.norm(dim=-1,keepdim=True)<.035)&aligned
        delta=torch.where(near,end,approach)-tcp
        delta=delta*(.09/delta.norm(dim=-1,keepdim=True).clamp_min(.09))
        path=tcp[:,None]+t*delta[:,None]
        grip=grip+1
    else:
        closed=(history[:,-1,14:16].abs().sum(-1,keepdim=True)<.035 if holding is None
                else holding.reshape(-1,1))
        vertical=p.new_tensor([0.,0.,1.])
        item=poses[batch,bindings[:,ROLES.index("object")],:3,3]
        goal=physical["goal_point"]+spec.release_height*vertical
        if holding is not None:
            offset=tcp-item
            goal=goal+torch.where(closed,offset,0.)
        # Approach the rim with a top-down wrist and the jaw axis pointing
        # toward the outside edge of the bowl.
        radial=p[:,:2]-item[:,:2]
        rim=(radial.norm(dim=-1,keepdim=True)>.035 if rim_grasp is None
             else torch.full_like(radial[:,:1],rim_grasp,dtype=torch.bool))
        if rim_retry_angle is not None:
            turn=rim_retry_angle.reshape(-1,1)
            radial=torch.cat((radial[:,:1]*turn.cos()-radial[:,1:2]*turn.sin(),
                              radial[:,:1]*turn.sin()+radial[:,1:2]*turn.cos()),dim=-1)
            p=torch.cat((item[:,:2]+radial,p[:,2:3]+.005),dim=-1)
        orientation=F.normalize(history[:,-1,10:14],dim=-1)
        # PandaOmron reports the hand body quaternion. The OSC site's jaw
        # axis is the hand's -Y axis, so offset the target yaw by -90°.
        yaw=torch.atan2(radial[:,1:2],radial[:,:1])-math.pi/2.
        # A top-down wrist with this jaw yaw is a half-turn about a
        # horizontal axis. Compose its quaternion with the current inverse.
        desired_axis=torch.cat(((yaw/2.).cos(),(yaw/2.).sin(),torch.zeros_like(yaw)),-1)
        xyz=orientation[:,:3]
        relative=orientation[:,3:4]*desired_axis-torch.cross(desired_axis,xyz,dim=-1)
        scalar=(desired_axis*xyz).sum(-1,keepdim=True)
        relative=torch.where(scalar>=0.,relative,-relative)
        angle=2.*torch.atan2(relative.norm(dim=-1,keepdim=True),scalar.abs())
        active=rim & ~closed
        rotation=torch.where(active,F.normalize(relative,dim=-1)*angle.clamp_max(.4),0.)
        pregrasp=p+torch.where(rim,.13,.08)*vertical
        horizontal=(tcp[:,:2]-p[:,:2]).norm(dim=-1,keepdim=True)
        aligned=(angle<.12) | ~active
        rim_xy_tolerance=torch.where(tcp[:,2:3]<pregrasp[:,2:3]-.03,.025,.012)
        error=p-tcp
        fine=rim & aligned & (error.norm(dim=-1,keepdim=True)<.035)
        touchdown=p+torch.where(fine,.5*error,0.)
        approach=torch.where((horizontal<torch.where(rim,rim_xy_tolerance,.035)) & aligned,touchdown,pregrasp)
        if rim_retry_angle is not None:
            clear=(tcp[:,2:3]<p[:,2:3]+.07) & (horizontal>.035)
            retreat=torch.cat((tcp[:,:2],pregrasp[:,2:3]),dim=-1)
            approach=torch.where(clear,retreat,approach)
        tool_near=((tcp-p).norm(dim=-1,keepdim=True)<torch.where(rim,.006,.025)) & aligned
        over_goal=(tcp[:,:2]-goal[:,:2]).norm(dim=-1,keepdim=True)<.045
        min_height=p[:,2:3]+.08 if lift_height is None else lift_height.reshape(-1,1)
        clearance=torch.maximum(torch.maximum(tcp[:,2:3],goal[:,2:3]+.07),min_height)
        transfer=torch.cat((goal[:,:2],clearance),-1)
        lift=torch.cat((tcp[:,:2],clearance),-1)
        carry=torch.where(over_goal,goal,torch.where(tcp[:,2:3]>=clearance-.015,transfer,lift))
        tray_release=torch.zeros_like(closed)
        if placement_front is not None:
            separation=tcp-goal
            depth=(separation*placement_front).sum(-1,keepdim=True)
            across=separation-depth*placement_front-separation[:,2:3]*vertical
            lateral=across.norm(dim=-1,keepdim=True)
            in_corridor=(lateral<.042)&(separation[:,2:3].abs()<.085)
            staged=goal+.32*placement_front+.055*vertical
            inserting=goal+.035*vertical
            retreat=tcp+(.26-depth).clamp_min(0.)*placement_front
            outside=torch.where(depth<.18,retreat,staged)
            carry=torch.where(in_corridor,torch.where(depth>.025,inserting,goal),outside)
            lean,_=wrist_delta(history[:,-1,10:14],-vertical-.61*placement_front,keep_roll=True)
            rotation=torch.where(closed,lean,rotation)
            # Leave room for the bowl to move as it settles after release.
            tray_release=closed&(depth>-.08)&(depth<.090)&(lateral<.042)&(separation[:,2:3].abs()<.025)
        if lift_height is not None:
            carry=torch.where(tcp[:,2:3]<min_height-.012,lift,carry)
        end=torch.where(closed,carry,approach)
        end=torch.where(tray_release,tcp,end)
        rotation=torch.where(tray_release,0.,rotation)
        # A 16-step chunk can approach a distant waypoint over several
        # observations. Its endpoint must stay within the tracking envelope.
        delta=end-tcp
        delta=delta*(.09/delta.norm(dim=-1,keepdim=True).clamp_min(.09))
        path=tcp[:,None]+t*delta[:,None]
        release=((tcp-goal).norm(dim=-1,keepdim=True)<.022)|tray_release
        grip=torch.where((closed & ~release) | (~closed & tool_near),grip+1,grip-1)
    return torch.cat((path,path-tcp[:,None],rotation[:,None]*t,grip[:,None].expand(-1,HORIZON,-1)),-1),desired
