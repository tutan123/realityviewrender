"""Detector consistency and visible edges on held-out Japanese front images, not true tracking labels."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from rvr.evaluation.edge_check import counts,metrics
from rvr.data.six_masks import SHA
from rvr.training.v16_pairs import CACHE,TEST_JP
from rvr.evaluation.v16_eval import ARMS,OUT


def matches(real,generated,threshold=.5):
    """Maximize the count above threshold, then overlap. Boxes from the same frame only."""
    def array(x):
        z=np.asarray(x,dtype=float).reshape(-1,4)
        if not np.isfinite(z).all() or (z[:,2:]<=z[:,:2]).any():raise ValueError('Invalid detection')
        return z
    def area(box):
        return np.prod(box[:,2:]-box[:,:2],axis=-1)
    a,b=array(real),array(generated)
    if not 0<threshold<=1:raise ValueError('Invalid overlap threshold')
    i=np.minimum(a[:,None,2:],b[:,2:])-np.maximum(a[:,None,:2],b[:,:2])
    intersection=np.prod(i.clip(0),axis=-1)
    iou=intersection/(area(a)[:,None]+area(b)[None,:]-intersection)
    ok=iou>=threshold
    r,c=linear_sum_assignment(np.where(ok,1+iou/(1+min(iou.shape)),0),maximize=True)
    n=int(ok[r,c].sum())
    return dict(real=len(a),predicted=len(b),matched=n,missing=len(a)-n,extra=len(b)-n)


@torch.inference_mode()
def detections(net,rgb):
    result=[]
    for start in range(0,len(rgb),2):
        images=torch.tensor(np.ascontiguousarray(rgb[start:start+2]),device='cuda').permute(0,3,1,2).float()/255
        for pred in net(list(images)):
            sizes=pred['boxes'][:,2:]-pred['boxes'][:,:2]
            ids=pred['labels']
            keep=(pred['scores']>=.5)&torch.isin(ids,ids.new_tensor([3,4,6,8]))&(sizes.prod(-1)>=64)
            result.append(pred['boxes'][keep].cpu().numpy())
    return result


def assess(net,key,a):
    truth=np.load(Path('tmp/cross/scenes')/key/'reference.npy')[::4]
    boxes=detections(net,truth)
    candidates={'teacher':np.load(a.cache/'valid'/key/'rgb.npy')[::4],
                **{name:np.load(a.out/key/(name+'.npy')) for name in ARMS}}
    result={}
    for arm,video in candidates.items():
        if video.shape!=truth.shape:raise ValueError('Inconsistent current times')
        rows=[matches(r,p) for r,p in zip(boxes,detections(net,video),strict=True)]
        edge=metrics(np.sum([counts(x,y) for x,y in zip(video,truth,strict=True)],axis=0))
        result[arm]=dict(boxes={k:sum(r[k] for r in rows) for k in rows[0]},edge=edge)
        print(key,arm,result[arm]['boxes'],edge['f1'],flush=True)
    return result


if __name__=='__main__':
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,default=Path('tmp/base15/maskrcnn.pth'))
    p.add_argument('--cache',type=Path,default=CACHE)
    p.add_argument('--out',type=Path,default=OUT)
    a=p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with a.weights.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:raise ValueError('Unexpected Mask R-CNN')
    net=maskrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,min_size=384,max_size=672)
    net.load_state_dict(torch.load(a.weights,weights_only=True,map_location='cpu'),strict=True)
    net.eval().requires_grad_(False).cuda()
    data={site:assess(net,'jp'+site+'-front',a) for site in TEST_JP}
    (a.out/'objects.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
