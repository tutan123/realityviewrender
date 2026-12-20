"""Cache optional object-class masks for the Japanese multi-camera observations.

These masks identify potentially moving classes, not optical motion or track IDs.
Only source tokens in a given experiment are read by six_project.py.
"""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from rvr.data.cross_scenes import JP,Index,WIDE,japan_groups
from rvr.data.japan_geometry_v15 import read_rgb
from rvr.data.six_depth import STARTS

SHA='73cbd0190fcbe3ba339921fbce2c3a0b6bb9126c9a133c85e43a2a8e060a109e'


def union(pred):
    import torch
    # TorchVision COCO indices, including people and two-wheelers.
    accepted=pred['scores']>=.5
    accepted&=torch.isin(pred['labels'],pred['labels'].new_tensor([1,2,3,4,6,7,8]))
    return (pred['masks'][accepted,0]>=.5).any(dim=0).cpu().numpy()


def run(a):
    import torch
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
    with a.weights.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:raise ValueError('Unexpected Mask R-CNN checkpoint')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model=maskrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,min_size=384,max_size=672)
    model.load_state_dict(torch.load(a.weights,weights_only=True,map_location='cpu'),strict=True)
    model.cuda().eval().requires_grad_(False)
    db=Index(a.data,'v2.X-train',(WIDE,))
    a.out.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        for site in a.sites:
            groups=japan_groups(db,site,STARTS[site],37)
            for t,group in enumerate(groups):
                rows=[r for r in (*group[:6],group[-1]) if not (a.out/(r['token']+'.npz')).exists()]
                if not rows:continue
                rgb=np.stack([read_rgb(db,r,(504,294)) for r in rows])
                tensor=torch.tensor(rgb,device='cuda').permute(0,3,1,2).float()/255.
                torch.cuda.synchronize()
                start=perf_counter()
                masks=[]
                for batch in tensor.split(2):
                    masks.extend(union(pred) for pred in model(list(batch)))
                elapsed=perf_counter()-start
                for r,m in zip(rows,masks,strict=True):
                    path=a.out/(r['token']+'.npz')
                    if m.shape!=(294,504):raise ValueError('Misaligned segmentation')
                    np.savez(path,id=r['token'],mask=np.packbits(m),seconds=elapsed/len(rows))
                print(site,t,round(elapsed,3),round(float(np.mean(masks)),5),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('tmp/cross/japan'))
    p.add_argument('--weights',type=Path,default=Path('tmp/base15/maskrcnn.pth'))
    p.add_argument('--out',type=Path,default=Path('tmp/base15/masks'))
    p.add_argument('--sites',nargs='+',default=['15367','1341','2144'],choices=STARTS)
    run(p.parse_args())
