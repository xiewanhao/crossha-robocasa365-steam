"""Causal SAM2 propagation, initialized once from one CAP-Net instance in the first view."""
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import torch
from .capnet import Part


class VideoDoor:
    def __init__(self, predictor):
        self.model=predictor
        self.state=None
        self.key=None
        self.last_center=None
        self.last_mask=None

    @torch.inference_mode()
    def advance(self,rgb,depth,k,pose,whole,visible):
        self.last_mask=None
        if self.state is None:
            doors=[(key,p) for key,p in visible.items() if p.category==4 and len(p.points)>=100]
            if len(doors)!=1:
                return None
            self.key,part=doors[0]
            self.last_center=np.median(part.points,axis=0)
            mask=np.zeros(depth.shape,np.uint8)
            cv2.fillConvexPoly(mask,cv2.convexHull(part.pixels.astype(np.int32)),1)
            mask=mask.astype(bool)&whole
            with TemporaryDirectory() as tmp:
                Image.fromarray(rgb).save(Path(tmp)/"00000.jpg",quality=99)
                self.state=self.model.init_state(tmp,offload_video_to_cpu=True,offload_state_to_cpu=True)
            self.model.add_new_mask(self.state,frame_idx=0,obj_id=1,mask=mask)
            frame=0
        else:
            frame=self.state["num_frames"]
            size=self.model.image_size
            im=np.asarray(Image.fromarray(rgb).resize((size,size))).copy()
            tensor=torch.from_numpy(im).permute(2,0,1).float()/255
            tensor=(tensor-tensor.new_tensor([.485,.456,.406])[:,None,None])/tensor.new_tensor([.229,.224,.225])[:,None,None]
            # The upstream predictor indexes frames by ID; retained temporal memory is in its output dictionaries.
            self.state["images"]={frame:tensor}
            self.state["num_frames"]=frame+1
        frame_id,ids,logits=next(self.model.propagate_in_video(self.state,start_frame_idx=frame,max_frame_num_to_track=0))
        assert frame_id==frame and ids==[1]
        mask=(logits[0,0].cpu().numpy()>0)&whole&np.isfinite(depth)&(depth>0)
        self.last_mask=mask
        v,u=np.where(mask)
        if len(u)<64:
            return None
        idx=np.random.default_rng(63).choice(len(u),min(2048,len(u)),replace=False)
        u,v=u[idx],v[idx]
        xyz=np.column_stack((u,v,np.ones(len(u))))@np.linalg.inv(k).T*depth[v,u,None]
        world=xyz@pose[:3,:3].T+pose[:3,3]
        center=np.median(world,axis=0)
        if np.linalg.norm(center-self.last_center)>.18:
            return None
        self.last_center=center
        return Part(4,world,np.column_stack((u,v)),None,None,0.)
