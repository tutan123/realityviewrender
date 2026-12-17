"""Optional single-view geometry check. Requires Microsoft's MoGe 3 source and dependencies."""
import argparse
import hashlib
from pathlib import Path
import time
import numpy as np

SHA='9b41b7b9f65ad80aab7ad686f5e9cc0d1fd33f1964022618dfbcd52fc1fb7925'

def probe(checkpoint,src,dest,indices,steps=3,tokens=1200):
    import torch
    from moge.model.v3 import MoGeModel
    with checkpoint.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:
            raise ValueError('Expected microsoft/moge-3-vitl model.pt')
    state=torch.load(checkpoint,weights_only=True,map_location='cpu')
    net=MoGeModel(**state['model_config'])
    net.load_state_dict(state['model'],strict=True)
    del state
    net.eval().cuda()
    frames=np.load(src,mmap_mode='r')
    if frames.shape[1:]!=(480,640,3):raise ValueError('Expected TeslaCam fixture frames')
    if min(indices)<0 or max(indices)>=len(frames):raise ValueError('Frame out of bounds')
    depths=[];focals=[];normal=[]
    torch.cuda.reset_peak_memory_stats()
    for i in indices:
        img=torch.from_numpy(frames[i,:,:,::-1].copy()).cuda().permute(2,0,1).float()/255.
        torch.cuda.synchronize()
        start=time.perf_counter()
        out=net.infer(img,num_tokens=tokens,refine_steps=steps)
        z=out['depth'].cpu().numpy()
        k=out['intrinsics'].cpu().numpy()*np.array([[640.],[480.],[1.]])
        normals=out['normal'].cpu().numpy()
        usable=np.isfinite(z)&(z>0)
        if usable.mean()<.1 or not np.isfinite(k).all():raise ValueError('Invalid geometry')
        y,x=np.indices(z.shape)
        road=(y>316)&(y<413)&(abs(x-320)<(y-240)*.91)&usable
        h=np.median((y[road]-k[1,2])*z[road]/k[1,1]) if road.any() else None
        print('frame',i,'s',round(time.perf_counter()-start,3),'valid',round(usable.mean(),3),
              'fx',round(k[0,0],1),'apparent road height',h,flush=True)
        depths.append(z);focals.append(k);normal.append(normals)
    dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez(dest,indices=indices,depth=depths,K=focals,normal=normal,refinement=steps,tokens=tokens)
    print('peak MiB',round(torch.cuda.max_memory_allocated()/2**20))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path)
    p.add_argument('frames',type=Path)
    p.add_argument('dest',type=Path)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--indices',type=int,nargs='+')
    g.add_argument('--count',type=int,help='Leading input frames including pre-roll for road_view.py')
    p.add_argument('--refine',type=int,default=3,choices=range(4))
    p.add_argument('--tokens',type=int,default=1200)
    a=p.parse_args()
    if a.count is not None and a.count<1:p.error('Use a positive count')
    indices=list(range(a.count)) if a.count else (a.indices or [18,19,20,46,63,74])
    probe(a.checkpoint,a.frames,a.dest,indices,a.refine,a.tokens)
