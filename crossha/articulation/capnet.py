"""Inference-only CAP-Net port for CPU Macs, using the authors' trained parameters.

PointNet++ uses CPU FPS/radius-grouping and inverse-distance 3-NN interpolation.
Chunked processing avoids the original CUDA extension's full neighborhood buffer.
"""
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from unittest.mock import patch
import sys
import copy

import cv2
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]


class AdaptiveConv:
    @staticmethod
    def apply(padded, filters):
        _, h, w, kh, kw = filters.shape
        result = torch.zeros_like(padded[:, :, :h, :w])
        for i in range(kh):
            for j in range(kw):
                result.addcmul_(padded[:, :, i:i+h, j:j+w], filters[:, None, :, :, i, j])
        return result


class DinoFeatures(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.model = torch.hub.load(str(source), "dinov2_vits14", source="local", pretrained=False)

    def forward(self, x):
        tokens = self.model.forward_features(x)["x_norm_patchtokens"]
        return tokens.transpose(1, 2).reshape(x.shape[0], 384, x.shape[2]//14, x.shape[3]//14)


class FeatUp(nn.Module):
    def __init__(self, upstream):
        super().__init__()
        sys.path.insert(0, str(upstream / "FeatUp"))
        module = ModuleType("portable_adaptive_conv")
        module.AdaptiveConv = AdaptiveConv
        with patch.dict(sys.modules, {"featup.adaptive_conv_cuda.adaptive_conv": module}):
            from featup.upsamplers import JBUStack
            from featup.layers import ChannelNorm
        self.model = nn.Sequential(DinoFeatures(upstream / "dinov2"), ChannelNorm(384))
        self.upsampler = JBUStack(384)

    def forward(self, image):
        return self.upsampler(self.model(image), image)


def farthest(x, count):
    result = np.empty(count, np.int64)
    distance = np.full(len(x), np.inf)
    idx = 0
    for i in range(count):
        result[i] = idx
        delta = x - x[idx]
        np.minimum(distance, np.einsum('ij,ij->i', delta, delta), out=distance)
        idx = distance.argmax()
    return result


class PointNetwork:
    def __init__(self, state, device="cpu"):
        self.s = {k:v.to(device) for k,v in state.items() if k.startswith(("pts_encoder.","pose_score_net."))}

    def mlp(self, x, name):
        layer = 0
        while (base := f"{name}.layer{layer}") + ".conv.weight" in self.s:
            w = self.s[base+".conv.weight"].flatten(1)
            x = F.linear(x,w,self.s.get(base+".conv.bias"))
            bn = base+".bn.bn."
            scale = self.s[bn+"weight"] * torch.rsqrt(self.s[bn+"running_var"] + 1e-5)
            x = F.relu(x * scale + (self.s[bn+"bias"] - self.s[bn+"running_mean"]*scale))
            layer += 1
        assert layer > 0
        return x

    def __call__(self, xyz, features):
        clouds, skips = [xyz], [features]
        for level, count in enumerate((2048,1024,512,256)):
            sampled = xyz[farthest(xyz, count)]
            tree = cKDTree(xyz)
            outputs = []
            for branch, neighbors in enumerate((64,128)):
                radius = .05 * 2**(level+branch)
                lists = tree.query_ball_point(sampled, radius, return_sorted=True)
                groups = np.empty((count, neighbors), np.int64)
                for n, inds in enumerate(lists):
                    groups[n].fill(inds[0])
                    clipped = inds[:neighbors]
                    groups[n,:len(clipped)] = clipped
                chunks = []
                for start in range(0, count, 32):
                    idx = groups[start:start+32]
                    local = torch.from_numpy(xyz[idx] - sampled[start:start+len(idx),None]).to(features.device)
                    inp = torch.cat((local,features[idx]),-1)
                    chunks.append(self.mlp(inp,f"pts_encoder.SA_modules.{level}.mlps.{branch}").amax(1))
                outputs.append(torch.cat(chunks))
            xyz, features = sampled, torch.cat(outputs,-1)
            clouds.append(xyz)
            skips.append(features)
        for level in reversed(range(4)):
            d, idx = cKDTree(clouds[level+1]).query(clouds[level],k=3)
            weights = 1 / (d + 1e-8)
            weights = torch.from_numpy((weights / weights.sum(1,keepdims=True)).astype('float32')).to(features.device)
            interp = (features[idx] * weights[...,None]).sum(1)
            features = self.mlp(torch.cat((interp,skips[level]),-1),f"pts_encoder.FP_modules.{level}.mlp")
        heads = []
        for name in ("offset","nocs_layer","rgbd_seg_layer"):
            n = "pose_score_net."+name+"."
            z = F.linear(features,self.s[n+"0.weight"].squeeze(-1),self.s[n+"0.bias"])
            z = F.batch_norm(z,self.s[n+"1.running_mean"],self.s[n+"1.running_var"],
                             self.s[n+"1.weight"],self.s[n+"1.bias"]).relu()
            heads.append(F.linear(z,self.s[n+"3.weight"].squeeze(-1),self.s[n+"3.bias"]))
        return heads


@dataclass
class Part:
    category: int
    points: np.ndarray
    pixels: np.ndarray
    pose: np.ndarray | None
    size: np.ndarray | None
    inlier_fraction: float


def similarity(a,b):
    x,y = a-a.mean(0), b-b.mean(0)
    u,s,v = np.linalg.svd(y.T@x)
    sign = np.array([1,1,np.linalg.det(u@v)])
    r = (u*sign)@v
    scale = s@sign/max((x*x).sum(),1e-10)
    return scale,r,b.mean(0)-scale*(r@a.mean(0))


def recover_pose(canonical, points, rng):
    best = np.zeros(len(points), bool)
    threshold = max(.005, np.linalg.norm(np.ptp(points, axis=0))*.06)
    for _ in range(64):
        idx = rng.choice(len(points),5,replace=False)
        s,r,t = similarity(canonical[idx],points[idx])
        ok = np.linalg.norm(s*(canonical@r.T)+t-points,axis=1) < threshold
        if ok.sum() > best.sum():
            best = ok
    if best.sum() < 6:
        return None
    scale,r,t = similarity(canonical[best],points[best])
    pose = np.eye(4); pose[:3,:3],pose[:3,3] = r,t
    return pose,2*np.abs(canonical[best]).max(0)*scale,float(best.mean())


class CAPNet:
    def __init__(self, weights=ROOT/"runs/capnet_models", roi_size=224, point_count=4096, video=False, device="cpu"):
        if roi_size % 14 or point_count < 2048:
            raise ValueError("ROI must be patch-aligned; PointNet++ samples 2048 centroids")
        self.size, self.n = roi_size, point_count
        self.device = torch.device(device)
        upstream = ROOT/"upstream"
        sys.path.insert(0,str(upstream/"sam2"))
        from sam2.build_sam import build_sam2, build_sam2_video_predictor
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        build = build_sam2_video_predictor if video else build_sam2
        self.sam = SAM2ImagePredictor(build("configs/sam2.1/sam2.1_hiera_l.yaml",
                         str(weights/"sam2.1_hiera_large.pt"),device=device))
        if video:
            self.sam.model.fill_hole_area=0  # CPU lacks the optional CUDA postprocessing extension.
        state = torch.load(weights/"ckpt.pth",weights_only=True,map_location="cpu",mmap=True)["model_state_dict"]
        self.up = FeatUp(upstream).eval().to(self.device)
        self.up.load_state_dict({k.removeprefix("featup."):v for k,v in state.items() if k.startswith("featup.")}, strict=True)
        self.points = PointNetwork(state,self.device)

    @torch.inference_mode()
    def predict(self, rgb, depth, K, world_from_camera, object_mask, seed=0):
        return self.predict_variants(rgb, depth, K, world_from_camera, object_mask, seed=seed)["full"]

    @torch.inference_mode()
    def predict_variants(self, rgb, depth, K, world_from_camera, object_mask, *, variants=("full",), seed=0):
        """Share a single network forward across part postprocessing interventions."""
        if set(variants) - {"full", "no_offset", "no_nocs"}:
            raise ValueError(f"Unknown part inference variants: {variants}")
        rng = np.random.default_rng(seed)
        sample = self.sample_inputs(rgb, depth, K, object_mask, rng)
        if sample is None:
            return {name: [] for name in variants}
        unit, feat, xyz, u, v = sample
        offset, nocs, semantic = (x.cpu() for x in self.points(unit,feat))
        labels = semantic.argmax(1).numpy()
        canonical = (nocs.reshape(-1,10,3,32)[torch.arange(self.n),labels].argmax(-1).numpy()-15.5)/31
        results = {}
        for name in variants:
            points = unit if name == "no_offset" else unit+offset.numpy()
            results[name] = self._cluster(labels, points, xyz, world_from_camera, u, v, canonical,
                                         recover=name != "no_nocs", rng=copy.deepcopy(rng))
        return results

    @torch.no_grad()
    def sample_inputs(self, rgb, depth, K, object_mask, rng):
        """Return the exact normalized cloud, frozen features and source pixels used by CAP-Net."""
        mask = object_mask & np.isfinite(depth) & (depth>0)
        rows, cols = np.where(mask)
        if len(rows) < 50:
            return None
        center = ((cols.max()+cols.min())/2,(rows.max()+rows.min())/2)
        side = max(np.ptp(cols)+1,np.ptp(rows)+1)*1.15
        gain = self.size / side
        affine = np.array([[gain,0,self.size/2-center[0]*gain],[0,gain,self.size/2-center[1]*gain]])
        size = (self.size,self.size)
        image = cv2.warpAffine(rgb,affine,size,flags=cv2.INTER_LINEAR)
        uv = np.stack(np.meshgrid(np.arange(rgb.shape[1]),np.arange(rgb.shape[0])),axis=-1).astype('float32')
        source = cv2.warpAffine(uv,affine,size,flags=cv2.INTER_NEAREST).astype(int)
        valid = cv2.warpAffine(mask.astype('uint8'),affine,size,flags=cv2.INTER_NEAREST)>0
        rr,cc = np.where(valid)
        idx = rng.choice(len(rr),self.n,replace=len(rr)<self.n)
        rr,cc = rr[idx],cc[idx]
        u,v = source[rr,cc].T
        z = depth[v,u]
        xyz = (np.column_stack((u,v,np.ones(len(z)))) @ np.linalg.inv(K).T * z[:,None]).astype('float32')
        mid = (xyz.max(0)+xyz.min(0))/2
        radius = np.linalg.norm(xyz-mid,axis=1).max()
        if radius < 1e-6:
            return None
        unit = (xyz-mid)/radius
        color = torch.from_numpy(image.copy()).permute(2,0,1)[None].to(self.device,dtype=torch.float32) / 255
        norm = (color - color.new_tensor([.485,.456,.406])[None,:,None,None])/color.new_tensor([.229,.224,.225])[None,:,None,None]
        self.sam.set_image(image)
        sam_features = self.sam._features["high_res_feats"]
        features = [F.interpolate(f,size=size,mode="bilinear",align_corners=False)[0,:,rr,cc].T for f in (*sam_features,self.up(norm))]
        feat = torch.cat((color[0,:,rr,cc].T,*features),dim=1)
        return unit, feat, xyz, u, v

    @staticmethod
    def _cluster(labels, clusters, xyz, world_from_camera, u, v, canonical, *, recover, rng):
        parts = []
        for cat in np.unique(labels):
            if cat == 0:
                continue
            ids = np.flatnonzero(labels==cat)
            bandwidth = {3:.02,5:.07}.get(int(cat),.1)
            cluster = DBSCAN(eps=bandwidth,min_samples=5).fit_predict(clusters[ids])
            for inst in set(cluster)-{-1}:
                chosen = ids[cluster==inst]
                if len(chosen) < 12:
                    continue
                world = xyz[chosen]@world_from_camera[:3,:3].T+world_from_camera[:3,3]
                fit = recover_pose(canonical[chosen],world,rng) if recover else (None,None,0.)
                if fit is not None:
                    parts.append(Part(int(cat),world,np.stack((u[chosen],v[chosen]),-1),*fit))
        return parts
