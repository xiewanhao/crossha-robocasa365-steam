"""The V1 policy loop carries I1 → I6 through one live state and one checkpoint."""
from dataclasses import asdict, dataclass
from itertools import product
from math import radians
from time import perf_counter
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from .contracts import ACTION_SPACES, HORIZON, ACTION_WIDTH, SKILLS, compile_call
from .network import Backbone, ROLES, SKILL_NAMES, close_door_approach, reference_trajectory


def checkpoint_has_trained_repair(checkpoint, path):
    if "trained_stages" in checkpoint:
        return "repair" in checkpoint["trained_stages"]

    # Older policies only recorded completed repair training in the stage file.
    stage_path = path.with_name("repair.pt")
    if not stage_path.is_file():
        return False
    stage = torch.load(stage_path, map_location="cpu", weights_only=True)
    if not stage.get("history"):
        return False
    repair = {key: value for key, value in checkpoint["model"].items() if key.startswith("repair.")}
    return bool(repair) and all(
        key in stage["model"] and torch.equal(value.cpu(), stage["model"][key])
        for key, value in repair.items()
    )


def placement_near_receptacle(item, receptacle, goal, tolerance, front=None):
    center=np.median(item.points,axis=0)
    if receptacle.proposal!="bowl:receptacle":
        delta=center-goal
        if front is None:
            return np.linalg.norm(delta)<=tolerance
        depth=delta@front
        across=delta[:2]-depth*front[:2]
        return -.08<=depth<=.115 and np.linalg.norm(across)<=.045 and abs(delta[2])<=.045
    # The bowl catch volume lies below the release waypoint. Verify the
    # settled object's position against the observed bowl instead.
    low,high=np.quantile(receptacle.points,[.05,.95],axis=0)
    middle=(low+high)/2.
    half=np.maximum((high-low)*.45,.015)
    return (np.all(np.abs(center[:2]-middle[:2])<=half[:2])
            and low[2]-.025<=center[2]<=high[2]+.035)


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
    def __init__(self, backbone, network, perception, action_space, *, repair_enabled=False,
                 exclude_completed_bindings=False):
        if action_space not in ACTION_SPACES:
            raise ValueError(f"Unsupported action space: {action_space}")
        self.backbone,self.net,self.perception,self.action_space=backbone,network.eval(),perception,action_space
        self.device=next(self.net.parameters()).device
        self.repair_enabled=repair_enabled
        self.exclude_completed_bindings=exclude_completed_bindings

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
        by_kind={}
        for index, uid in enumerate(visible):
            by_kind.setdefault(kinds[uid], []).append(index)
        proposals=[snapshot.parts[uid].proposal for uid in visible]
        owners=[proposal.removesuffix(":receptacle").removesuffix(":object") for proposal in proposals]
        completed={}
        if self.exclude_completed_bindings:
            for call in progress:
                if call.get("status")=="completed" and call.get("skill") in allowed:
                    name=call["skill"]
                    bindings=call.get("bindings",{})
                    key=tuple(bindings.get(role) for role,_ in SKILLS[name].roles)
                    completed.setdefault(name,set()).add(key)
        feasible={}
        for name in allowed:
            roles=[role for role,_ in SKILLS[name].roles]
            candidates=product(*(by_kind.get(kind, ()) for _,kind in SKILLS[name].roles))
            pairs=[choice for choice in candidates if len(set(choice)) == len(choice)]
            if "object" in roles and "receptacle" in roles:
                obj, receptacle = roles.index("object"), roles.index("receptacle")
                pairs=[choice for choice in pairs if owners[choice[obj]] != owners[choice[receptacle]]]
            if name in completed:
                pairs=[choice for choice in pairs if tuple(proposals[i] for i in choice) not in completed[name]]
            if pairs:
                feasible[name]=pairs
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
        roles=[role for role,_ in SKILLS[chosen].roles]
        role_scores=binding[0, [ROLES.index(role) for role in roles]]
        choices=self.tensor(feasible[chosen],torch.long)
        total_scores=role_scores.gather(1,choices.T).sum(0)
        selected=feasible[chosen][int(total_scores.argmax())]
        bindings={role:visible[i] for role,i in zip(roles,selected)}
        invocation=compile_call(chosen,bindings,kinds,target=target)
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

    @staticmethod
    def visible_invocation(inv, snapshot, proposals):
        if set(inv.bindings.values())<=snapshot.parts.keys():
            return inv
        kinds=dict(inv.spec.roles)
        bindings=inv.bindings.copy()
        for role,uid in inv.bindings.items():
            if uid in snapshot.parts:
                continue
            visible=[part.uid for part in snapshot.parts.values()
                     if part.proposal==proposals[role] and part.kind==kinds[role]]
            if len(visible)!=1:
                return None
            bindings[role]=visible[0]
        return compile_call(inv.skill,bindings,{uid:p.kind for uid,p in snapshot.parts.items()},
                            target=inv.target,tolerance=inv.tolerance)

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
        prompt_progress=list(initial_progress)
        trace=[]
        for index,next_skill in enumerate(plan if plan is not None else (None,)*max_invocations):
            snapshot=self.perception.update(backend.observe())
            capture=isinstance(self.backbone,Backbone)
            try:
                selected=self.decide(task,snapshot,prompt_progress,allowed if next_skill is None else (next_skill,),
                                     target=None if targets is None else targets[index],capture=capture)
                inv,prefill=selected if capture else (selected,None)
            except ValueError as err:
                candidates=[dict(uid=uid,kind=part.kind,proposal=part.proposal)
                            for uid,part in snapshot.parts.items()]
                progress.append(dict(status="failed",reason=str(err),tick=snapshot.tick,candidates=candidates))
                break
            if target_for is not None:
                inv=compile_call(inv.skill,inv.bindings,{k:p.kind for k,p in snapshot.parts.items()},target=target_for(inv.skill))
            selected_bindings={role:snapshot.parts[uid].proposal for role,uid in inv.bindings.items()}
            if overrides is not None and overrides.has("bind"):
                try:
                    inv=overrides.bind(index,inv,snapshot)
                except ValueError as err:
                    progress.append(dict(status="failed",reason=str(err),tick=snapshot.tick))
                    break
            semantic_bindings={role:snapshot.parts[uid].proposal for role,uid in inv.bindings.items()}
            if overrides is not None and overrides.align_enabled:
                movement=overrides.align(backend,inv,snapshot,carrying=False)
                if movement:
                    trace.append(dict(skill=inv.skill,phase="base_align",steps=movement))
                    snapshot=self.perception.update(backend.observe())
                    prefill=None
            cache=None
            table,pending={},None
            placed_ticks=0
            near_ticks=0
            grasp_lift=None
            grasp_observed=False
            rim_retry=0
            rim_stall=0
            prior_rim_pose=None
            door_origin=None
            door_stage=0
            previous_sources={}
            status,reason="timeout","block_budget"
            aligned_carry=False
            inconsistent=0
            for block in range(max_blocks+1):
                block_start=perf_counter()
                if getattr(backend,"success",False):
                    status,reason="completed","task_success"
                    break
                rebound=self.visible_invocation(inv,snapshot,semantic_bindings)
                if rebound is None and hasattr(backend,"hold"):
                    for _ in range(5):
                        backend.hold(2)
                        snapshot=self.perception.update(backend.observe())
                        rebound=self.visible_invocation(inv,snapshot,semantic_bindings)
                        if rebound is not None or backend.done or backend.success:
                            break
                if rebound is None:
                    status,reason="failed","bound_part_missing"
                    break
                if rebound is not inv:
                    inv=rebound
                    cache,prefill,pending=None,None,None
                    table.clear()
                if overrides is not None and overrides.align_enabled and not aligned_carry:
                    movement=overrides.align(backend,inv,snapshot,carrying=True)
                    if movement:
                        trace.append(dict(skill=inv.skill,phase="base_align_with_payload",steps=movement))
                        snapshot=self.perception.update(backend.observe())
                        aligned_carry=True
                        rebound=self.visible_invocation(inv,snapshot,semantic_bindings)
                        if rebound is None:
                            status,reason="failed","bound_part_missing_after_alignment"
                            break
                        inv=rebound
                        cache,prefill,pending=None,None,None
                        table.clear()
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
                if cache is None:
                    options={"prefill":prefill} if capture else {}
                    cache=self.backbone.encode(task,snapshot.images,snapshot.summary,prompt_progress,inv,
                                               **options).tokens.to(self.device)[None]
                    prefill=None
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
                placement_front=None
                if inv.skill=="place_in_microwave":
                    target=snapshot.parts[inv.bindings["receptacle"]].proposal
                    fixture=getattr(backend,"fixed",{}).get(target.removesuffix(":receptacle")+":door")
                    if fixture is not None:
                        placement_front=-fixture[:3,1]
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
                    if hasattr(backend,"last_gripper"):
                        released=grasp_observed and backend.last_gripper<0.
                    else:
                        released=np.abs(snapshot.proprio[-1,14:16]).sum()>.04
                    near=placement_near_receptacle(item,receptacle,goal,inv.tolerance,placement_front)
                    placed_ticks=placed_ticks+1 if near and released else 0
                    if placed_ticks>=2:
                        status,reason="completed","placement_observed"
                        break
                    if placed_ticks==1 and hasattr(backend,"hold"):
                        backend.hold(HORIZON)
                        snapshot=self.perception.update(backend.observe())
                        continue
                if getattr(backend,"done",False):
                    status,reason="failed","environment_ended"
                    break
                if inconsistent>=2:
                    status,reason="failed","execution_consistency"
                    break
                if block==max_blocks:
                    break
                corrected=dict(table)
                delta=0.
                gain=0.
                oracle_reference = overrides is not None and overrides.has("reference")
                if (self.repair_enabled and inv.spec.repair_limit and not oracle_reference and
                        raw is not None and evidence is not None and abs(evidence-float(raw[0][0,0]))>2*inv.tolerance):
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
                if oracle_reference:
                    corrected=overrides.fields(inv,snapshot,self.tensor)
                reference_options={}
                if inv.skill=="place_in_microwave" and hasattr(backend,"last_gripper"):
                    item=snapshot.parts[inv.bindings["object"]]
                    if item.proposal in ("bowl","vegetable"):
                        reference_options["rim_grasp"]=item.proposal=="bowl"
                    tcp_world=snapshot.world_from_base[:3,:3]@snapshot.proprio[-1,7:10]+snapshot.world_from_base[:3,3]
                    grasp_radius=.075 if item.proposal=="bowl" else .055
                    separation=np.linalg.norm(item.points-tcp_world,axis=1).min()
                    near=separation<grasp_radius
                    holding=backend.last_gripper>0. and near
                    grasp_observed|=holding
                    if item.proposal=="bowl" and not aligned_carry and not holding:
                        wrist=snapshot.proprio[-1,10:14]
                        stalled=(prior_rim_pose is not None and separation<.15
                                 and np.linalg.norm(tcp_world-prior_rim_pose[0])<.006
                                 and abs(wrist@prior_rim_pose[1])>.9997)
                        rim_stall=rim_stall+1 if stalled else 0
                        if rim_retry<2 and (backend.last_gripper>0. or rim_stall>=4):
                            rim_retry+=1
                            rim_stall=0
                        prior_rim_pose=tcp_world,wrist.copy()
                    else:
                        rim_stall=0
                        prior_rim_pose=None
                    if not holding:
                        grasp_lift=None
                    elif grasp_lift is None:
                        grasp_lift=float(tcp_world[2]+.16)
                    base_height=float(snapshot.world_from_base[2,3])
                    reference_options["holding"]=self.tensor([holding],torch.bool)
                    if grasp_lift is not None:
                        reference_options["lift_height"]=self.tensor([grasp_lift-base_height])
                    if placement_front is not None and aligned_carry:
                        base=snapshot.world_from_base
                        reference_options["placement_front"]=self.tensor(placement_front@base[:3,:3])[None]
                    if rim_retry and not holding:
                        turn=-35. if rim_retry==1 else 35.
                        reference_options["rim_retry_angle"]=self.tensor([radians(turn)])
                ref=None
                if inv.skill=="close_door":
                    part=snapshot.parts[inv.bindings["part"]]
                    fixed=getattr(backend,"fixed",{}).get(part.proposal)
                    if fixed is not None:
                        base=snapshot.world_from_base
                        if door_origin is None:
                            door_origin=base[:3,:3]@snapshot.proprio[-1,7:10]+base[:3,3]
                        front=self.tensor((-fixed[:3,1])@base[:3,:3])[None]
                        anchor=self.tensor((door_origin-base[:3,3])@base[:3,:3])[None]
                        pose=poses[:,binds[0,ROLES.index("part")]]
                        ref,door_stage=close_door_approach(corrected,pose,history,front,anchor,door_stage)
                if ref is None:
                    ref,planned=reference_trajectory(inv.skill,self.tensor([inv.target]),corrected,poses,binds,history,
                                                     **reference_options)
                else:
                    planned=self.tensor([[0.]])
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
                else:
                    inconsistent=0
            progress.append(dict(invocation=asdict(inv),bindings=semantic_bindings,selected_bindings=selected_bindings,
                                 tick=snapshot.tick,status=status,reason=reason))
            if status!="completed" or getattr(backend,"success",False):
                break
            # Match the completed-call records used to encode training episodes.
            prompt_progress.append(dict(skill=inv.skill,bindings=semantic_bindings,status=status))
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
