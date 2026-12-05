"""Fetch and validate official composite demonstrations for SteamInMicrowave."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


TASK = "SteamInMicrowave"
REPO = "nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos"
DATES = {"pretrain": "20250714", "target": "20250814"}
NAME = "annotation.human.subtask_name"
STAGE = "annotation.human.subtask_stage"
INDEX = "subtask_idx"
LABEL_COLUMNS = (NAME, STAGE, INDEX)
VEGETABLE_STEP = "PickPlaceSinkToCounter"
BOWL_STEP = "PickPlaceCounterToMicrowave"


class SubtaskAnnotationError(ValueError):
    """The frame annotations do not support the requested experiment protocol."""


def split_for(layout):
    bucket=int.from_bytes(hashlib.sha256(f"crossha-v1-20261203:{layout}".encode()).digest()[:4],"big")%10
    return "val" if bucket in (0,1) else "test" if bucket==2 else "train"


def download(root, split, episodes, *, revision=None, workers=4, videos=False):
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.hf_api import RepoFile

    api = HfApi()
    root = root / split
    path = f"{split}/composite/{TASK}/{DATES[split]}/lerobot"
    manifest = root / "source.json"
    if manifest.exists():
        prior = json.loads(manifest.read_text())["revision"]
        if revision is not None and revision != prior:
            raise ValueError(f"{root} already contains data from {prior}")
        revision = prior
    if revision is None:
        revision = api.dataset_info(REPO).sha
    files = {
        x.path.removeprefix(path + "/"): x
        for x in api.list_repo_tree(REPO, path_in_repo=path, repo_type="dataset",
                                    revision=revision, recursive=True)
        if isinstance(x, RepoFile)
    }
    tables = sorted(p for p in files if p.startswith("data/") and p.endswith(".parquet"))
    if episodes is not None and not 1 <= episodes <= len(tables):
        raise ValueError(f"Requested {episodes} episodes, found {len(tables)} at {path}")
    if not tables:
        raise FileNotFoundError(f"No parquet episodes at {path}")
    selected = tables[:episodes]
    members = selected + [p for p in files if p.startswith("meta/")]
    for table in selected:
        key = Path(table).stem
        members.extend(f"extras/{key}/{f}" for f in ("ep_meta.json", "model.xml.gz", "states.npz"))
        if videos:
            clips=[p for p in files if p.startswith("videos/") and Path(p).stem==key and p.endswith(".mp4")]
            if not clips:
                raise FileNotFoundError(f"Missing official RGB video for {table}")
            members.extend(clips)
    missing = set(members) - files.keys()
    if missing or "meta/tasks.jsonl" not in files:
        raise FileNotFoundError(f"Official composite episode files missing under {path}: {sorted(missing)[:4]}")

    def fetch(member):
        destination = root / member
        if destination.is_file() and destination.stat().st_size == files[member].size:
            return
        src = hf_hub_download(REPO, files[member].path, repo_type="dataset", revision=revision,
                              endpoint=api.endpoint)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp = destination.with_suffix(destination.suffix + ".partial")
        shutil.copyfile(src, temp)
        if temp.stat().st_size != files[member].size:
            raise ValueError(f"Incomplete download: {member}")
        temp.replace(destination)

    root.mkdir(parents=True, exist_ok=True)
    # Pin the revision before launching transfers so restart cannot mix revisions.
    payload = dict(repo=REPO, revision=revision, path=path, requested=len(selected), videos=videos)
    temp = manifest.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2))
    temp.replace(manifest)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fetch, members))
    print(f"{split}: {len(selected)} official episodes at {revision}", flush=True)


@dataclass
class Episode:
    table: Path
    meta: dict
    xml: str
    states: np.ndarray
    action: np.ndarray
    proprio: np.ndarray
    names: np.ndarray | None
    stages: np.ndarray | None
    segment_index: np.ndarray | None

    def recover_labels(self, env):
        """Use the upstream labeler when the distributed parquet predates annotations."""
        if self.names is not None:
            return "official_parquet"
        from .native import restore_env_state
        from robocasa.utils.subtask_labeling.steaming_food.steam_in_microwave import SteamInMicrowaveLabeler

        labeler = SteamInMicrowaveLabeler()
        labeler.setup(env, self.meta)
        history = []
        for t, state in enumerate(self.states):
            restore_env_state(env, state)
            history.append(labeler.per_step(env, t))
        labels = labeler.resolve(history)
        issues = labeler.validate(labels)
        if issues:
            raise SubtaskAnnotationError(f"Official replay labeler rejected {self.table}: {issues}")
        self.names = labels.subtask_name
        self.stages = labels.subtask_stage
        self.segment_index = labels.subtask_idx
        return "official_replay_labeler"

    def segment(self, name, stage):
        if self.names is None:
            raise SubtaskAnnotationError(f"Missing official per-frame labels: {self.table}")
        indices = np.flatnonzero((self.names == name) & (self.stages == stage))
        if not indices.size or np.any(np.diff(indices) != 1):
            raise SubtaskAnnotationError(f"Expected one contiguous {name}/{stage} segment in {self.table}")
        return int(indices[0]), int(indices[-1] + 1)

    @property
    def after_vegetable_place(self):
        _, t = self.segment(VEGETABLE_STEP, "place")
        if t >= len(self.states):
            raise SubtaskAnnotationError(f"Demonstration ends before bowl placement: {self.table}")
        return t


def read_episode(root, table):
    import pyarrow.parquet as pq

    reader = pq.ParquetFile(table)
    present = set(LABEL_COLUMNS) & set(reader.schema_arrow.names)
    if present and present != set(LABEL_COLUMNS):
        raise ValueError(f"Incomplete official annotation columns in {table}: {sorted(present)}")
    columns = ["frame_index", "observation.state", "action", *sorted(present)]
    tab = reader.read(columns=columns)
    action = np.asarray(tab["action"].to_pylist(), dtype=np.float32)
    proprio = np.asarray(tab["observation.state"].to_pylist(), dtype=np.float32)
    n = len(action)
    if action.shape != (n, 12) or proprio.shape != (n, 16) or not n:
        raise ValueError(f"Invalid demonstration tensor shapes in {table}")
    if not np.array_equal(tab["frame_index"].to_numpy(), np.arange(n)):
        raise ValueError(f"Noncontiguous frame indices in {table}")
    if not np.isfinite(action).all() or not np.isfinite(proprio).all():
        raise ValueError(f"Nonfinite demonstration values in {table}")
    extras = root / "extras" / table.stem
    with np.load(extras / "states.npz", allow_pickle=False) as archive:
        states = archive["states"]
    if states.ndim != 2 or len(states) != n or not np.isfinite(states).all():
        raise ValueError(f"Simulator states do not align with {table}: {states.shape}")
    with gzip.open(extras / "model.xml.gz", "rt") as stream:
        xml = stream.read()
    meta = json.loads((extras / "ep_meta.json").read_text())
    names = stages = segment_index = None
    if present:
        rows = [json.loads(line) for line in (root / "meta/tasks.jsonl").read_text().splitlines() if line]
        labels = {row["task_index"]: row["task"] for row in rows}
        names = np.asarray([labels[i] for i in tab[NAME].to_pylist()])
        stages = np.asarray([labels[i] for i in tab[STAGE].to_pylist()])
        segment_index = tab[INDEX].to_numpy()
    return Episode(table, meta, xml, states, action, proprio, names, stages, segment_index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--split", choices=DATES, required=True)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--revision")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--videos",action="store_true",help="Include official RGB clips for reprojection verification")
    args = parser.parse_args()
    download(args.raw,args.split,args.episodes,revision=args.revision,workers=args.workers,videos=args.videos)


if __name__ == "__main__":
    main()
