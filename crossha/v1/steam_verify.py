"""Measure replay fidelity and summarize independent PA and PB rollout outcomes."""

import argparse
import json
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np

from .cli import native_assets
from .native import reset_demo
from .steam_data import read_episode
from .steam_prepare import make_rig


def check_depth(rig, view, *, samples=128):
    geometry=view.segmentation[...,1]==int(mujoco.mjtObj.mjOBJ_GEOM)
    valid=geometry & np.isfinite(view.depth) & (view.depth>0)
    v,u=np.nonzero(valid)
    chosen=np.linspace(0,len(v)-1,min(samples,len(v)),dtype=int)
    camera=view.world_from_camera
    group=np.array([0,1,0,0,0,0],dtype=np.uint8)
    ids=np.zeros(1,dtype=np.int32)
    errors=[]
    for i in chosen:
        ray=np.linalg.solve(view.intrinsics,np.array([u[i],v[i],1.]))
        point=ray*float(view.depth[v[i],u[i]])
        length=np.linalg.norm(point)
        direction=camera[:3,:3]@(point/length)
        intersect=mujoco.mj_ray(rig.model,rig.data,camera[:3,3].copy(),direction,group,True,-1,ids)
        if intersect>=0 and ids[0]==view.segmentation[v[i],u[i],0]:
            errors.append(abs(length-intersect)*1000.)
    return dict(sampled=len(chosen),same_geom=len(errors),mean_mm=float(np.mean(errors)) if errors else None,
                p95_mm=float(np.percentile(errors,95.)) if errors else None)


def check_render(args):
    table=next(iter(sorted((args.raw/"data").rglob("*.parquet"))),None)
    if table is None:
        raise FileNotFoundError("No official parquet to check")
    clips=list((args.raw/"videos").rglob(f"{table.stem}.mp4"))
    if not clips:
        raise FileNotFoundError("Use steam_data --videos for the aligned official RGB clips")
    episode=read_episode(args.raw,table)
    rig,_=make_rig(episode,native_assets(args),256)
    outputs={}
    try:
        reset_demo(rig.model,rig.data,episode.states[0])
        for view in rig.frame(0,episode.proprio[0]).cameras:
            matches=[p for p in clips if any(component.endswith(view.name) for component in p.parts)]
            if len(matches)!=1:
                raise ValueError(f"Expected one video for {view.name}, found {len(matches)}")
            reader=cv2.VideoCapture(str(matches[0]))
            try:
                ok,frame=reader.read()
            finally:
                reader.release()
            if not ok or frame.shape!=view.rgb.shape:
                raise ValueError(f"Video frame does not match render shape: {matches[0]}")
            rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            mse=float(np.mean((rgb.astype(np.float32)-view.rgb.astype(np.float32))**2))
            outputs[view.name]=dict(psnr_db=20.*math.log10(255./math.sqrt(mse)) if mse else None,
                                    identical=(mse==0),valid_depth_pixels=int((np.isfinite(view.depth)&(view.depth>0)).sum()),
                                    depth_to_mesh=check_depth(rig,view))
    finally:
        rig.close()
    return dict(episode=str(table), frame=0, cameras=outputs)


def wilson(successes, total):
    z=1.959963984540054
    p=successes/total
    scale=1.+z*z/total
    mean=(p+z*z/(2.*total))/scale
    width=z*math.sqrt(p*(1.-p)/total+z*z/(4.*total*total))/scale
    return [max(0.,mean-width),min(1.,mean+width)]


def decision_metrics(rollouts,gt):
    expected_count=attempted=skill_correct=joint_correct=0
    for row in rollouts:
        expected=row.get("expected_calls")
        if not expected:
            continue
        expected_count+=len(expected)
        initial_count=1 if row["protocol"]=="PA" else 0
        for truth,actual in zip(expected,row["progress"][initial_count:]):
            attempted+=1
            selected=actual.get("invocation",{}).get("skill")
            correct=selected==truth["skill"]
            skill_correct+=correct
            joint_correct+=correct and actual.get("selected_bindings")==truth["bindings"]
    if not expected_count:
        return None
    return dict(expected=expected_count,attempted=attempted,
                skill_correct=skill_correct if "select" not in gt else None,
                skill_accuracy=skill_correct/attempted if attempted and "select" not in gt else None,
                skill_and_binding_correct=joint_correct if "bind" not in gt else None,
                skill_and_binding_accuracy=joint_correct/attempted if attempted and "bind" not in gt else None)


def summarize(root):
    groups={}
    for protocol in ("PA","PB"):
        for item in sorted(root.glob(f"{protocol}-*.json")):
            result=json.loads(item.read_text())
            evaluation=json.dumps(result.get("evaluation"),sort_keys=True)
            key=(result["protocol"],tuple(result.get("gt",[])),tuple(result.get("privileged_used",[])),
                 result.get("stage"),evaluation)
            groups.setdefault(key,[]).append(result)
    if not groups:
        raise FileNotFoundError(f"No PA or PB episode reports in {root}")
    summaries=[]
    for (protocol,gt,privileged,stage,evaluation),rollouts in groups.items():
        seeds={row["seed"] for row in rollouts}
        if len(seeds)!=len(rollouts):
            raise ValueError(f"Multiple {protocol} rows share an evaluation seed")
        total=len(rollouts)
        successes=sum(row["state"]["official_success"] for row in rollouts)
        phases={name:sum(row["state"][name] for row in rollouts)/total
                for name in ("vegetable_in_bowl","bowl_in_microwave","door_closed","turned_on")}
        timings=[block["elapsed_ms"] for row in rollouts for block in row["trace"] if "elapsed_ms" in block]
        summary=dict(protocol=protocol,episodes=total,successes=successes,success_rate=successes/total,
                     wilson_ci95=wilson(successes,total),subtask_end_state_rates=phases,gt=gt,
                     privileged_used=privileged,block_ms_p50_p95=np.percentile(timings,[50,95]).tolist() if timings else None)
        decisions=decision_metrics(rollouts,gt)
        if decisions is not None:
            summary["decisions"]=decisions
        if stage is not None:
            summary["stage"]=stage
        settings=json.loads(evaluation)
        if settings is not None:
            summary["evaluation"]=settings
        summaries.append(summary)
    return summaries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="operation",required=True)
    render=sub.add_parser("render")
    render.add_argument("--raw",type=Path,required=True)
    render.add_argument("--assets",type=Path)
    summary=sub.add_parser("summary")
    summary.add_argument("--results",type=Path,required=True)
    args=parser.parse_args()
    result=check_render(args) if args.operation=="render" else summarize(args.results)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
