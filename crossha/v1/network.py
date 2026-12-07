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


def reference_trajectory(skill, invocation_target, fields, poses, bindings, history, *, holding=None, lift_height=None,
                         rim_retry_angle=None):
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
            radial=p-physical["pivot"]
            rotation=v*desired
            theta=desired*t[:,:,0]
            vv=v[:,None]
            r=radial[:,None]
            along=(r*vv).sum(-1,keepdim=True)*vv
            path=physical["pivot"][:,None]+along+(r-along)*theta.cos().unsqueeze(-1)+torch.cross(vv.expand_as(r),r,dim=-1)*theta.sin().unsqueeze(-1)
        else:
            path=p[:,None]+t*(v*desired)[:,None]
        near=(torch.linalg.vector_norm(p-tcp,dim=-1,keepdim=True)<.10).unsqueeze(1)
        # Interpolate from the current tool toward the contact before following the part.
        path=torch.where(near,path,tcp[:,None]+t*(p-tcp)[:,None])
        grip=(near[:,0].float()*2-1) if skill!="close_door" else grip-1
    elif skill=="press_start":
        end=p+physical["axis"]*scale
        approach=p-.03*physical["axis"]
        near=(torch.linalg.vector_norm(approach-tcp,dim=-1,keepdim=True)<.025)
        delta=torch.where(near,end,approach)-tcp
        delta=delta*(.09/delta.norm(dim=-1,keepdim=True).clamp_min(.09))
        path=tcp[:,None]+t*delta[:,None]
        grip=grip-1
    else:
        closed=(history[:,-1,14:16].abs().sum(-1,keepdim=True)<.035 if holding is None
                else holding.reshape(-1,1))
        vertical=p.new_tensor([0.,0.,1.])
        item=poses[batch,bindings[:,ROLES.index("object")],:3,3]
        goal=physical["goal_point"]+spec.release_height*vertical
        if holding is not None:
            offset=tcp-item
            goal=goal+torch.where(closed,offset,0.)
        # For a rim contact, close the jaws across the radial direction.
        # Either sign of the jaw axis gives the same pinch.
        radial=p[:,:2]-item[:,:2]
        rim=radial.norm(dim=-1,keepdim=True)>.035
        if rim_retry_angle is not None:
            turn=rim_retry_angle.reshape(-1,1)
            radial=torch.cat((radial[:,:1]*turn.cos()-radial[:,1:2]*turn.sin(),
                              radial[:,:1]*turn.sin()+radial[:,1:2]*turn.cos()),dim=-1)
            p=torch.cat((item[:,:2]+radial,p[:,2:3]+.005),dim=-1)
        orientation=F.normalize(history[:,-1,10:14],dim=-1)
        x,y,z,w=orientation.unbind(-1)
        jaw=torch.stack((1.-2.*(y*y+z*z),2.*(x*y+w*z)),-1)
        dot=(jaw*radial).sum(-1,keepdim=True)
        radial=torch.where(dot>=0.,radial,-radial)
        yaw=torch.atan2(radial[:,1:2],radial[:,:1])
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
        approach=torch.where((horizontal<torch.where(rim,rim_xy_tolerance,.035)) & aligned,p,pregrasp)
        if rim_retry_angle is not None:
            clear=(tcp[:,2:3]<p[:,2:3]+.07) & (horizontal>.035)
            retreat=torch.cat((tcp[:,:2],pregrasp[:,2:3]),dim=-1)
            approach=torch.where(clear,retreat,approach)
        tool_near=((tcp-p).norm(dim=-1,keepdim=True)<torch.where(rim,.012,.025)) & aligned
        over_goal=(tcp[:,:2]-goal[:,:2]).norm(dim=-1,keepdim=True)<.045
        min_height=p[:,2:3]+.08 if lift_height is None else lift_height.reshape(-1,1)
        clearance=torch.maximum(torch.maximum(tcp[:,2:3],goal[:,2:3]+.07),min_height)
        transfer=torch.cat((goal[:,:2],clearance),-1)
        lift=torch.cat((tcp[:,:2],clearance),-1)
        carry=torch.where(over_goal,goal,torch.where(tcp[:,2:3]>=clearance-.015,transfer,lift))
        if lift_height is not None:
            carry=torch.where(tcp[:,2:3]<min_height-.012,lift,carry)
        end=torch.where(closed,carry,approach)
        # A 16-step chunk can approach a distant waypoint over several
        # observations. Its endpoint must stay within the tracking envelope.
        delta=end-tcp
        delta=delta*(.09/delta.norm(dim=-1,keepdim=True).clamp_min(.09))
        path=tcp[:,None]+t*delta[:,None]
        release=(tcp-goal).norm(dim=-1,keepdim=True)<.022
        grip=torch.where((closed & ~release) | (~closed & tool_near),grip+1,grip-1)
    return torch.cat((path,path-tcp[:,None],rotation[:,None]*t,grip[:,None].expand(-1,HORIZON,-1)),-1),desired
