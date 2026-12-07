"""C4 consumes calibrated RGB-D and whole-instance proposals."""
from collections import deque
from dataclasses import dataclass, field
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from .contracts import KINDS, POINT_COUNT, PROPRIO_WIDTH, PROPRIO_WINDOW


@dataclass
class Camera:
    name: str
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: np.ndarray
    world_from_camera: np.ndarray
    masks: dict[str, np.ndarray]
    segmentation: np.ndarray | None = None


@dataclass
class Observation:
    tick: int
    cameras: tuple[Camera, ...]
    world_from_base: np.ndarray
    proprio: np.ndarray
    proposals: dict[str, str]
    evidence: dict[str, float] = field(default_factory=dict)
    events: frozenset[str] = frozenset()
    calibrated_frames: dict[str, np.ndarray] = field(default_factory=dict)
    proprio_window: np.ndarray | None = None
    part_mask_fallback: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class TrackedPart:
    uid: str
    proposal: str
    kind: str
    points: np.ndarray
    world_from_part: np.ndarray
    tick: int
    source: str


def points_from_mask(view, mask):
    v, u = np.where(mask & np.isfinite(view.depth) & (view.depth > 0))
    rays = np.column_stack((u, v, np.ones_like(u))) @ np.linalg.inv(view.intrinsics).T
    return transform_points(view.world_from_camera, rays * view.depth[v,u,None])


def transform_points(T, x):
    return x @ T[:3,:3].T + T[:3,3]


def sample_points(points, n=POINT_COUNT, seed=13):
    if len(points) == 0:
        raise ValueError("A visible part needs nonempty geometry")
    rng = np.random.default_rng(seed)
    return points[rng.choice(len(points),n,replace=len(points)<n)].astype(np.float32)


@dataclass
class Snapshot:
    tick: int
    images: tuple[Image.Image, ...]
    parts: dict[str, TrackedPart]
    proprio: np.ndarray
    world_from_base: np.ndarray
    evidence: dict[str, float]
    events: frozenset[str]

    @property
    def summary(self):
        return ", ".join(f"{p.uid}={p.kind}" for p in self.parts.values()) or "No valid candidates"

    def geometry(self):
        parts = list(self.parts.values())
        base_from_world = np.linalg.inv(self.world_from_base)
        local = [transform_points(np.linalg.inv(p.world_from_part), sample_points(p.points)) for p in parts]
        poses = [base_from_world @ p.world_from_part for p in parts]
        return (
            np.asarray(local,dtype=np.float32).reshape(-1,POINT_COUNT,3),
            np.asarray(poses,dtype=np.float32).reshape(-1,4,4),
            np.array([KINDS.index(p.kind) for p in parts],dtype=np.int64),
        )


CAP_CATEGORIES = {"door":4, "drawer":5, "button":3}
WHOLE_KINDS = {"object", "receptacle"}


class Perception:
    def __init__(self, capnet, video_model=None, *, button_detector=None):
        self.capnet = capnet
        self.video_model = video_model
        self.button_detector = button_detector
        self.reset()

    def reset(self):
        self.next_id = 0
        self.previous = {}
        self.history = deque(maxlen=PROPRIO_WINDOW)
        self.video = {}
        self.last_tick = None

    @staticmethod
    def _fuse(groups, detections, distance=.065):
        if not groups or not detections:
            return groups + [[d] for d in detections]
        centers = np.array([np.median(g[0][0],axis=0) for g in groups])
        nearby = np.array([np.median(d[0],axis=0) for d in detections])
        distances = np.linalg.norm(centers[:,None]-nearby[None],axis=-1)
        matched = set()
        for i,j in zip(*linear_sum_assignment(distances)):
            if distances[i,j] < distance:
                groups[i].append(detections[j])
                matched.add(j)
        return groups + [[d] for j,d in enumerate(detections) if j not in matched]

    def update(self, obs):
        if self.last_tick is not None and obs.tick <= self.last_tick:
            raise ValueError("C4 observations must advance monotonically")
        if not obs.cameras or obs.proprio.shape!=(PROPRIO_WIDTH,) or not np.isfinite(obs.proprio).all():
            raise ValueError("Missing or invalid camera/proprioception packet")
        self.last_tick = obs.tick
        self.history.append(obs.proprio.astype(np.float32).copy())
        parts = {}
        predictions={}
        for proposal, kind in obs.proposals.items():
            groups = []
            button_frame = None
            if kind=="button" and self.button_detector is not None:
                button_frame=obs.calibrated_frames.get(proposal.removesuffix(":button")+":door")
            views=obs.cameras
            if button_frame is not None:
                cloud=self.button_detector.detect(views,proposal,button_frame)
                if cloud is not None:
                    groups=[[(cloud,None,0.,"dense_rgbd_button")]]
                    views=()
            for view in views:
                mask = view.masks.get(proposal)
                if mask is None:
                    continue
                if kind in WHOLE_KINDS:
                    xyz = points_from_mask(view,mask)
                    candidates = [(xyz,None,0.,"rgbd")] if len(xyz)>=32 else []
                else:
                    if kind not in CAP_CATEGORIES:
                        raise ValueError(f"Unsupported observation kind: {kind}")
                    prediction_key=(view.name,id(mask))
                    if prediction_key not in predictions:
                        predictions[prediction_key]=self.capnet.predict(view.rgb,view.depth,view.intrinsics,view.world_from_camera,mask)
                    predicted=predictions[prediction_key]
                    candidates = [(p.points,p.pose,p.inlier_fraction,"capnet") for p in predicted
                                  if p.category==CAP_CATEGORIES[kind]]
                    if self.video_model is not None and kind=="door" and view is obs.cameras[0]:
                        from ..articulation.video_door import VideoDoor
                        tracker = self.video.setdefault(proposal,VideoDoor(self.video_model))
                        tracked = tracker.advance(view.rgb, view.depth, view.intrinsics, view.world_from_camera, mask,
                                                  {str(i):p for i,p in enumerate(predicted) if p.category==4})
                        if tracked is not None and (len(candidates)!=1 or len(candidates[0][0])<100):
                            candidates = [(tracked.points,None,0.,"sam2_video")]
                groups = self._fuse(groups,candidates)
            if not groups and proposal in obs.part_mask_fallback:
                groups=[[(obs.part_mask_fallback[proposal],None,0.,"sim_part_mask")]]
            available = {k:p for k,p in self.previous.items() if p.kind==kind and p.proposal==proposal and obs.tick-p.tick<=3}
            for group in groups:
                cloud = np.concatenate([d[0] for d in group])
                center = np.median(cloud,axis=0)
                key = min(available,key=lambda n:np.linalg.norm(np.median(available[n].points,axis=0)-center),default=None)
                prior = available.get(key)
                cutoff = .24 if kind=="door" else .19
                same_labeled_part=(prior is not None and len(available)==1 and len(groups)==1
                                   and group[0][3]=="sim_part_mask"
                                   and prior.source in ("sim_part_mask","sim_supervision"))
                if prior is not None and (same_labeled_part or np.linalg.norm(np.median(prior.points,axis=0)-center)<cutoff):
                    available.pop(key)
                else:
                    self.next_id += 1
                    key,prior = f"part-{self.next_id}",None
                best = max(group,key=lambda d:d[2])
                if best[1] is not None:
                    pose = best[1].copy()
                else:
                    pose = np.eye(4)
                    if prior is not None:
                        pose[:3,:3] = prior.world_from_part[:3,:3]
                        center = prior.world_from_part[:3,3] + center - np.median(prior.points,axis=0)
                    pose[:3,3] = center
                parts[key] = TrackedPart(key,proposal,kind,cloud,pose,obs.tick,best[3])
        self.previous = {**{k:v for k,v in self.previous.items() if obs.tick-v.tick<=3}, **parts}
        if obs.proprio_window is not None:
            past=np.asarray(obs.proprio_window,dtype=np.float32)
            if past.shape!=(PROPRIO_WINDOW,PROPRIO_WIDTH) or not np.isfinite(past).all():
                raise ValueError("Invalid control-rate proprioception window")
        else:
            past = [self.history[0]]*(PROPRIO_WINDOW-len(self.history)) + list(self.history)
        evidence={uid:obs.evidence[p.proposal] for uid,p in parts.items() if p.proposal in obs.evidence}
        for uid,part in parts.items():
            if uid in evidence or part.kind!="door" or part.proposal not in obs.calibrated_frames:
                continue
            from ..articulation.door_tracking import face_angle
            local=transform_points(np.linalg.inv(obs.calibrated_frames[part.proposal]),part.points)
            angle=face_angle(local)
            if angle is not None:
                evidence[uid]=float(np.deg2rad(angle))
        return Snapshot(obs.tick,tuple(Image.fromarray(v.rgb) for v in obs.cameras),parts,np.stack(past),
                        obs.world_from_base,evidence,obs.events)
