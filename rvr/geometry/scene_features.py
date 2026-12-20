"""Offline VDA and Mask R-CNN passes on synchronized BGR frame arrays."""
import argparse
from pathlib import Path
import hashlib
import sys
import time
import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

def weights(path, prefix):
    with path.open('rb') as f:
        if not hashlib.file_digest(f,'sha256').hexdigest().startswith(prefix):
            raise ValueError(f'Checkpoint digest mismatch: {path}')
    return torch.load(path,map_location='cpu',weights_only=True)

def video_model(root):
    sys.path.insert(0,str(root/'Video-Depth-Anything-main'))
    from video_depth_anything.video_depth import VideoDepthAnything
    net=VideoDepthAnything(encoder='vits',features=64,out_channels=[48,96,192,384])
    net.load_state_dict(weights(root/'video_depth_anything_vits.pth',
                       '13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609'))
    return net.eval().cuda()

def segment_model(root):
    from torchvision.models.detection import maskrcnn_resnet50_fpn
    net=maskrcnn_resnet50_fpn(weights=None,weights_backbone=None,min_size=480,max_size=768,
                              box_score_thresh=.42,box_detections_per_img=40)
    net.load_state_dict(weights(root/'mask.pth','bf2d0c1e'))
    return net.eval().cuda()

class BoxTracks:
    """One-to-one short-gap IoU association. IDs are local to a single camera."""
    def __init__(self):
        self.tracks={}
        self.next_id=1

    def update(self,frame,boxes):
        ids=list(self.tracks)
        assigned={}
        if len(boxes) and ids:
            predicted=np.stack([self.tracks[k][0]+self.tracks[k][1]*(frame-self.tracks[k][2]) for k in ids])
            def area(b):
                return np.maximum(0,b[...,2:]-b[...,:2]).prod(axis=-1)
            a=predicted[:,None];b=boxes[None]
            overlap=np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).prod(-1)
            iou=overlap/(area(a)+area(b)-overlap+1e-6)
            rows,cols=linear_sum_assignment(-iou)
            assigned={c:ids[r] for r,c in zip(rows,cols) if iou[r,c]>.24}
        result=[]
        for j,box in enumerate(boxes):
            k=assigned.get(j)
            if k is None:
                k=self.next_id; self.next_id+=1
                velocity=np.zeros(4)
            else:
                old,v,t=self.tracks[k]
                velocity=.5*v+.5*(box-old)/(frame-t)
            self.tracks[k]=(box,velocity,frame)
            result.append(k)
        self.tracks={k:t for k,t in self.tracks.items() if frame-t[2]<=2}
        return result

def instances(net,frames):
    tracks=BoxTracks()
    labels=np.zeros(frames.shape[:-1],np.uint16)
    for start in range(0,len(frames),3):
        rgb=np.ascontiguousarray(frames[start:start+3,:,:,::-1])
        batch=torch.from_numpy(rgb).permute(0,3,1,2).cuda().float()/255.
        for j,result in enumerate(net(list(batch))):
            i=start+j
            keep=np.isin(result['labels'].cpu().numpy(),[1,2,3,4,6,7,8])
            boxes=result['boxes'].cpu().numpy()[keep]
            masks=result['masks'][:,0].cpu().numpy()[keep]
            ids=tracks.update(i,boxes)
            for key,mask in reversed(list(zip(ids,masks))):
                labels[i][mask>.4]=key
    return labels

@torch.inference_mode()
def run(a):
    root=a.root.resolve()
    models=(a.models or root).resolve()
    sys.path.insert(0,str(models/'deps'))
    net=(video_model if a.task=='vda' else segment_model)(models)
    for clip in a.clips:
        (root/clip).mkdir(parents=True,exist_ok=True)
        for camera in a.cameras:
            frames=np.load(root.parent/'v2'/clip/(camera+'.npy'),mmap_mode='r')
            then=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            if a.task=='vda':
                depth,_=net.infer_video_depth(np.ascontiguousarray(frames[:,:440,:,::-1]),10,input_size=a.size)
                if not np.isfinite(depth).all() or depth.std()<1e-6:
                    raise ValueError('invalid VDA prediction')
                x=depth.astype('f')
            else:
                x=instances(net,frames)
            np.save(root/clip/f'{camera}_{a.task}.npy',x)
            print(clip,camera,x.shape,x.min(),x.max(),round((x>0).mean(),4),
                  round(time.monotonic()-then,2),'s',round(torch.cuda.max_memory_allocated()/2**20),'MiB')
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('task',choices=['vda','tracks'])
    arg.add_argument('clips',nargs='+')
    arg.add_argument('--cameras',nargs='+',default=['front'])
    arg.add_argument('--size',type=int,default=308)
    arg.add_argument('--models',type=Path,help='Reuse local checkpoints and dependencies')
    arg.add_argument('--root',type=Path,default=Path('tmp/tesla/v3'))
    run(arg.parse_args())
