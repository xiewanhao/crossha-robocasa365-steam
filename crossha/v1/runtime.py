"""The V1 policy loop carries I1 → I6 through one live state and one checkpoint."""
from dataclasses import asdict, dataclass
from time import perf_counter
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from .contracts import ACTION_SPACES, HORIZON, ACTION_WIDTH, SKILLS, compile_call
from .network import Backbone, ROLES, SKILL_NAMES, reference_trajectory


@dataclass
class PendingRepair:
    before: float
    after: float
    gain: float
    planned_travel: float

    def verified(self, evidence):
        if evidence is None:
            return False
        before = abs(self.before + self.planned_travel - evidence)
        after = abs(self.after + self.planned_travel - evidence)
        return before - after >= max(.001, .5 * self.gain)


class Policy:
    def __init__(self, backbone, network, perception, action_space):
        if action_space not in ACTION_SPACES:
            raise ValueError(f"Unsupported action space: {action_space}")
        self.backbone,self.net,self.perception,self.action_space=backbone,network.eval(),perception,action_space
        self.device=next(self.net.parameters()).device

    def tensor(self,payload,kind=torch.float32):
        return torch.as_tensor(payload,dtype=kind,device=self.device)

    def geometry(self,snapshot):
        p,t,k=snapshot.geometry()
        hist=self.tensor(snapshot.proprio)[None]
        tokens,body=self.net.encode_geometry(self.tensor(p)[None],self.tensor(t)[None],self.tensor(k,torch.long)[None],hist)
        return tokens,body,self.tensor(t)[None],hist

    def decide(self,task,snapshot,progress,allowed,target=None,*,capture=False):
        visible=list(snapshot.parts)
        kinds={uid:p.kind for uid,p in snapshot.parts.items()}
        feasible=[name for name in allowed if all(k in kinds.values() for _,k in SKILLS[name].roles)]
        if not feasible:
            raise ValueError("No available candidates for requested skill")
        options={"capture":True} if capture else {}
        enc=self.backbone.encode(task,snapshot.images,snapshot.summary,progress,**options)
        points,poses,category_ids=snapshot.geometry()
        i1=enc.summary.to(self.device)[None]
        args=(i1,self.tensor(points)[None],self.tensor(poses)[None],
              self.tensor(category_ids,torch.long)[None],self.tensor(snapshot.proprio)[None])
        logits,_=self.net.select(*args)
        chosen=max(feasible,key=lambda name:float(logits[0,SKILL_NAMES.index(name)]))
        index=torch.tensor([SKILL_NAMES.index(chosen)],device=self.device)
        _,binding=self.net.select(*args,skill_index=index)
        args={}
        for role,kind in SKILLS[chosen].roles:
            candidates=[i for i,uid in enumerate(visible) if kinds[uid]==kind and uid not in args.values()]
            if role=="receptacle":
                obj=snapshot.parts[args["object"]].proposal
                candidates=[i for i in candidates if snapshot.parts[visible[i]].proposal.removesuffix(":receptacle")!=obj]
            if not candidates:
                raise ValueError(f"No compatible distinct candidate for {chosen}/{role}")
            selected=max(candidates,key=lambda i:float(binding[0,ROLES.index(role),i]))
            args[role]=visible[selected]
        invocation=compile_call(chosen,args,kinds,target=target)
        return (invocation,enc) if capture else invocation

    def field_update(self,snap,inv,i4,table,force,encoded):
        visible=list(snap.parts)
        tokens,body,poses,hist=encoded
        indices=self.tensor([[visible.index(inv.bindings[r]) if r in inv.bindings else 0 for r in ROLES]],torch.long)
        requests=tuple(pair for pair in inv.spec.requests if pair[0] not in table or
                       pair[0]=="coordinate" or pair[0] in force or float(table[pair[0]][1].exp().max())>1.6)
        goal=self.tensor([[inv.target/inv.spec.scale,inv.tolerance/inv.spec.scale]])
        if requests:
            table.update(self.net.fields(tokens,body,i4,inv.skill,indices,goal,requests))
        return indices,tuple(name for name,_ in requests)

    @torch.inference_mode()
    def run(self,backend,task,*,plan=None,allowed=SKILL_NAMES,targets=None,max_blocks=18,target_for=None,
            max_invocations=1,initial_progress=(),overrides=None):
        if backend.action_space!=self.action_space:
            raise ValueError("Checkpoint and executor use different action spaces")
        if plan is not None and not plan:
            raise ValueError("Empty skill plan")
        if max_blocks<1 or max_invocations<1:
            raise ValueError("Maximum blocks and invocations must be positive")
        self.perception.reset()
        progress=list(initial_progress)
        trace=[]
        for index,next_skill in enumerate(plan if plan is not None else (None,)*max_invocations):
            snapshot=self.perception.update(backend.observe())
            capture=isinstance(self.backbone,Backbone)
            try:
                selected=self.decide(task,snapshot,progress,allowed if next_skill is None else (next_skill,),
                                     target=None if targets is None else targets[index],capture=capture)
                inv,prefill=selected if capture else (selected,None)
            except ValueError as err:
                progress.append(dict(status="failed",reason=str(err),tick=snapshot.tick))
                break
            if target_for is not None:
                inv=compile_call(inv.skill,inv.bindings,{k:p.kind for k,p in snapshot.parts.items()},target=target_for(inv.skill))
            if overrides is not None and overrides.has("bind"):
                try:
                    inv=overrides.bind(index,inv,snapshot)
                except ValueError as err:
                    progress.append(dict(status="failed",reason=str(err),tick=snapshot.tick))
                    break
            if overrides is not None and overrides.align_enabled:
                movement=overrides.align(backend,inv,snapshot,carrying=False)
                if movement:
                    trace.append(dict(skill=inv.skill,phase="base_align",steps=movement))
                    snapshot=self.perception.update(backend.observe())
                    prefill=None
            options={"prefill":prefill} if capture else {}
            cache=self.backbone.encode(task,snapshot.images,snapshot.summary,progress,inv,**options).tokens.to(self.device)[None]
            table,pending={},None
            placed_ticks=0
            near_ticks=0
            previous_sources={}
            status,reason="timeout","block_budget"
            aligned_carry=False
            inconsistent=0
            for block in range(max_blocks+1):
                block_start=perf_counter()
                if not set(inv.bindings.values())<=snapshot.parts.keys() and hasattr(backend,"hold"):
                    for _ in range(5):
                        backend.hold(2)
                        snapshot=self.perception.update(backend.observe())
                        if set(inv.bindings.values())<=snapshot.parts.keys() or backend.done or backend.success:
                            break
                if not set(inv.bindings.values())<=snapshot.parts.keys():
                    status,reason="failed","bound_part_missing"
                    break
                if overrides is not None and overrides.align_enabled and not aligned_carry:
                    movement=overrides.align(backend,inv,snapshot,carrying=True)
                    if movement:
                        trace.append(dict(skill=inv.skill,phase="base_align_with_payload",steps=movement))
                        snapshot=self.perception.update(backend.observe())
                        aligned_carry=True
                        if not set(inv.bindings.values())<=snapshot.parts.keys():
                            status,reason="failed","bound_part_missing_after_alignment"
                            break
                # A native observed event can end a contact skill. The benchmark oracle lives outside Policy.
                key=inv.bindings.get("part") or inv.bindings.get("object")
                proposal=snapshot.parts[key].proposal
                receiver=inv.bindings.get("receptacle")
                event=f"{inv.skill}:{proposal}"
                if receiver is not None and getattr(backend,"task",None)=="SteamInMicrowave":
                    event+=f":{snapshot.parts[receiver].proposal}"
                if overrides is not None and overrides.has("termination"):
                    event_done=overrides.done(inv,snapshot)
                else:
                    event_done=event in snapshot.events
                if event_done:
                    status,reason="completed","observed_event"
                    break
                evidence=snapshot.evidence.get(key)
                rollback=None
                if pending is not None:
                    if not pending.verified(evidence):
                        table.pop("coordinate",None)
                        rollback="coordinate"
                    pending=None
                encoded=self.geometry(snapshot)
                sources={role:snapshot.parts[uid].source for role,uid in inv.bindings.items()}
                force={f for f,role in inv.spec.requests if sources[role]!=previous_sources.get(role)}
                if overrides is not None and overrides.has("fields"):
                    slots=list(snapshot.parts)
                    binds=self.tensor([[slots.index(inv.bindings[r]) if r in inv.bindings else 0 for r in ROLES]],torch.long)
                    table=overrides.fields(inv,snapshot,self.tensor)
                    requested=tuple(table)
                else:
                    binds,requested=self.field_update(snapshot,inv,cache,table,force,encoded)
                previous_sources=sources
                raw=table.get("coordinate")
                use_estimated_stop=overrides is None or not overrides.has("termination")
                if use_estimated_stop and raw is not None and evidence is not None and abs(evidence-inv.target)<=inv.tolerance:
                    status,reason="completed","observed_coordinate"
                    break
                if use_estimated_stop and raw is not None and evidence is None:
                    near_ticks=near_ticks+1 if abs(float(raw[0][0,0])-inv.target)<=inv.tolerance else 0
                    if near_ticks>=2:
                        status,reason="completed","estimated_coordinate"
                        break
                if use_estimated_stop and inv.skill=="place_in_microwave":
                    from .observation import transform_points
                    receptacle=snapshot.parts[inv.bindings["receptacle"]]
                    item=snapshot.parts[inv.bindings["object"]]
                    goal=transform_points(receptacle.world_from_part,table["goal_point"][0][0].cpu().numpy())
                    released=np.abs(snapshot.proprio[-1,14:16]).sum()>.04
                    near=np.linalg.norm(np.median(item.points,axis=0)-goal)<=inv.tolerance
                    placed_ticks=placed_ticks+1 if near and released else 0
                    if placed_ticks>=2:
                        status,reason="completed","placement_observed"
                        break
                if getattr(backend,"done",False):
                    status,reason="failed","environment_ended"
                    break
                if block==max_blocks:
                    break
                corrected=dict(table)
                delta=0.
                gain=0.
                if raw is not None and evidence is not None and abs(evidence-float(raw[0][0,0]))>2*inv.tolerance:
                    shift,estimated_gain=self.net.correct(raw[0],self.tensor([[evidence]]),raw[1],inv.skill)
                    delta=float(shift[0,0])
                    candidate=raw[0]+shift
                    before=float(raw[0][0,0])
                    after=float(candidate[0,0])
                    gain=float(estimated_gain[0,0])
                    if abs(before-evidence)-abs(after-evidence)>=max(.001,.5*gain) and 0<=after<=inv.spec.scale:
                        corrected["coordinate"]=(candidate,raw[1])
                    else:
                        delta=0.
                tokens,body,poses,history=encoded
                if overrides is not None and overrides.has("reference"):
                    corrected=overrides.fields(inv,snapshot,self.tensor)
                ref,planned=reference_trajectory(inv.skill,self.tensor([inv.target]),corrected,poses,binds,history)
                if delta:
                    pending=PendingRepair(float(raw[0][0,0]),float(corrected["coordinate"][0][0,0]),gain,float(planned[0,0]))
                scripted=overrides is not None and overrides.has("action")
                if scripted:
                    action=None
                else:
                    raw_action=self.net.actions(ref,body,tokens,binds,inv.skill,history[:,-1,7:10])[0]
                    action=decode_actions(raw_action,self.action_space).cpu().numpy()
                    validate_actions(action,self.action_space)
                trace.append(dict(tick=snapshot.tick,skill=inv.skill,bindings=inv.bindings,
                                  sources=sources,field_queries=requested,
                                  prefix_shape=list(cache.shape),reference_shape=list(ref.shape),reference=ref[0].cpu().tolist(),
                                  action_shape=list(action.shape) if action is not None else None,
                                  action=action.tolist() if action is not None else None,repair_delta=delta,rollback=rollback))
                if scripted:
                    trace[-1]["action_native"]=overrides.execute(backend,ref[0].cpu().numpy(),snapshot)
                else:
                    backend.execute(action)
                snapshot=self.perception.update(backend.observe())
                trace[-1]["elapsed_ms"]=(perf_counter()-block_start)*1000
                if overrides is not None and getattr(backend,"last_tcp_path",None) and (action is None or np.abs(action[:,:4]).max()<.08):
                    actual=np.asarray(backend.last_tcp_path)
                    desired=ref[0,:len(actual)].cpu().numpy()
                    error=np.linalg.norm(actual[:,:3]-desired[:,:3],axis=1)
                    last=Rotation.from_quat(history[0,-1,10:14].cpu().numpy())
                    measured=Rotation.from_quat(actual[:,3:7])*last.inv()
                    angular=(Rotation.from_rotvec(desired[:,6:9])*measured.inv()).magnitude()
                    rms_m=float(np.sqrt(np.mean(error**2)))
                    rms_deg=float(np.degrees(np.sqrt(np.mean(angular**2))))
                    trace[-1].update(tracking_rms_m=rms_m,tracking_rms_deg=rms_deg)
                    inconsistent=inconsistent+1 if rms_m>.03 or rms_deg>15. else 0
                    if inconsistent>=2 and not backend.success:
                        status,reason="failed","execution_consistency"
                        break
                else:
                    inconsistent=0
            progress.append(dict(invocation=asdict(inv),tick=snapshot.tick,status=status,reason=reason))
            if status!="completed" or getattr(backend,"success",False):
                break
        return dict(status=progress[-1]["status"],progress=progress,trace=trace)


def decode_actions(value,space):
    if space=="robocasa_normalized":
        out=value.tanh()
        # Controller mode and gripper close are signed, discrete source channels.
        out[...,4] = torch.where(value[...,4]>=0,1.,-1.)
        out[...,11] = torch.where(value[...,11]>=0,1.,-1.)
        return out
    if space=="panda_cartesian_m":
        out=torch.zeros_like(value)
        delta=value[...,5:8]*.007
        out[...,5:8]=delta*(.007/delta.norm(dim=-1,keepdim=True).clamp_min(.007))
        return out
    raise ValueError(f"Invalid space: {space}")


def validate_actions(packet,space):
    if packet.shape!=(HORIZON,ACTION_WIDTH) or not np.isfinite(packet).all():
        raise ValueError("I6 needs one finite 16 × 12 action block")
    if space=="robocasa_normalized" and np.max(np.abs(packet))<=1.000001:
        return
    if space=="panda_cartesian_m" and np.all(packet[:,:5]==0) and np.all(packet[:,8:]==0):
        if np.linalg.norm(packet[:,5:8],axis=1).max()<=.00700001:
            return
    raise ValueError(f"Action block violates {space}")
