"""Record individual scripted OSC calls from official pretrain stage resets."""

import argparse
import json
from pathlib import Path

from .native import restore_env_state
from .steam_data import SubtaskAnnotationError, read_episode
from .steam_eval import ScriptedExpert
from .steam_prepare import records
from .steam_world import SteamWorld, make_env, reset_episode


def record_episode(raw, table, index, args):
    episode = read_episode(raw,table)
    env = make_env(seed=index,split="pretrain",episode=episode)
    try:
        if episode.names is None:
            reset_episode(env,episode,0)
            episode.recover_labels(env)
        world = SteamWorld(env)
        microwave = world.microwave.name
        progress = []
        results = []
        for k,call in enumerate(records(episode,microwave)):
            if call.skill in args.skills:
                reset_episode(env,episode,call.start)
                result = record_call(env,SteamWorld(env),episode,call,index,k,progress,args)
                results.append(result)
            progress.append(dict(skill=call.skill,bindings=call.roles,status="completed"))
        return results
    finally:
        env.close()


def record_call(env, world, episode, call, seed, index, progress, args):
    skill = call.skill
    if skill=="place_in_microwave":
        item = call.roles["object"]
        receiver = "bowl" if item=="vegetable" else "microwave"
        predicate = "vegetable_in_bowl" if receiver=="bowl" else "bowl_in_microwave"
        bindings=dict(object=item,receptacle=receiver)
    else:
        predicate = "door_closed" if skill=="close_door" else "turned_on"
        bindings=dict(part="door" if skill=="close_door" else "button")

    def ready(state):
        if state[predicate] or state["turned_on"]:
            return False
        if skill=="place_in_microwave":
            return not world.grasped(item) and (
                item=="vegetable" or (state["vegetable_in_bowl"] and not state["door_closed"]))
        return (state["bowl_in_microwave"] and state["vegetable_in_bowl"]
                and (skill!="press_start" or state["door_closed"]))

    start = world.status()
    for frame in range(call.start, call.stop):
        if frame!=call.start:
            restore_env_state(env,episode.states[frame])
        initial = world.status()
        if ready(initial):
            break
    else:
        return dict(episode=episode.table.stem,frame=call.start,skill=skill,initial=start,
                    error="ineligible_demonstration_reset")
    if frame!=call.start:
        reset_episode(env,episode,frame)
        world=SteamWorld(env)
        initial=world.status()
        if not ready(initial):
            return dict(episode=episode.table.stem,frame=frame,skill=skill,initial=initial,
                        error="reconstructed_reset_changed_eligibility")
    result = dict(episode=episode.table.stem,frame=frame,annotated_start=call.start,skill=skill,initial=initial)

    expert = ScriptedExpert(env,record=True)
    if skill=="place_in_microwave":
        error=expert.place(item,receiver)
    elif skill=="close_door":
        error=expert.close_door()
    else:
        error=expert.press_start()
    state=world.status()
    if error is None and (not state[predicate] or expert.steps==0):
        error="skill_predicate_not_observed"
    expert.calls.append(dict(skill=skill,start=0,stop=expert.steps,bindings=bindings,error=error,**expert.boundaries))
    if error is None:
        expert.save_expert(args.out,seed,name=f"{episode.table.stem}-{index}-{skill}",initial_progress=progress,
                           source_reset=dict(episode=episode.table.stem,frame=frame))
    return dict(result,error=error,state=state,pairs=expert.steps if error is None else 0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,required=True,help="Provenance-verified official pretrain demonstrations")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--episode-offset",type=int,default=0)
    parser.add_argument("--episodes",type=int,default=1)
    parser.add_argument("--skills",nargs="+",default=["close_door","press_start"],
                        choices=("place_in_microwave","close_door","press_start"))
    args=parser.parse_args()
    if args.episode_offset<0 or args.episodes<1:
        parser.error("Episode offset must be nonnegative and episode count positive")
    manifest=args.raw/"source.json"
    if not manifest.is_file() or not json.loads(manifest.read_text())["path"].startswith("pretrain/"):
        parser.error("Expert replay requires official pretrain demonstrations")
    tables=sorted((args.raw/"data").rglob("*.parquet"))
    stop=args.episode_offset+args.episodes
    if stop>len(tables):
        parser.error(f"Only {len(tables)} official pretrain demonstrations are available")
    for index in range(args.episode_offset,stop):
        table=tables[index]
        try:
            for result in record_episode(args.raw,table,index,args):
                print(json.dumps(result),flush=True)
        except SubtaskAnnotationError as error:
            print(json.dumps(dict(episode=table.stem,error=str(error))),flush=True)


if __name__=="__main__":
    main()
