"""Depth Anything 3 Large. Short overlapping sequences; keep relative scales explicit."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
import cv2
from safetensors.torch import load_file

def load(root):
    sys.path[:0]=[str(root/'deps'),str(root/'Depth-Anything-3-main'/'src')]
    from depth_anything_3.cfg import create_object
    from omegaconf import OmegaConf
    config=(root/'config.json').read_bytes()
    if hashlib.sha1(b'blob '+str(len(config)).encode()+b'\0'+config).hexdigest()!='0680c064efa7a3f8fa5ff4387d7748000fffe987':
        raise ValueError('Unexpected DA3-Large config')
    path=root/'model.safetensors'
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!='eaf2ae06df55889ad23eb245c82e2dd2a30c0cbf7e3d873a118fa5ed27a3e421':
            raise ValueError('Unexpected DA3-Large checkpoint')
    net=create_object(OmegaConf.create(json.loads(config)['config']))
    params={k.removeprefix('model.'):v for k,v in load_file(path).items()}
    # Safetensors stores one copy of tied parameters. Reuse only exact Parameter aliases.
    registered=dict(net.named_parameters(remove_duplicate=False))
    known={id(v):k for k,v in registered.items() if k in params}
    for k,v in registered.items():
        if k not in params and id(v) in known:
            params[k]=params[known[id(v)]]
    net.load_state_dict(params,strict=True)
    print('Verified DA3-Large, tensors',len(params))
    return net.eval().cuda()

@torch.inference_mode()
def predict(net,frames,width=504,height=350):
    imgs=np.stack([cv2.resize(im[:440],(width,height),interpolation=cv2.INTER_AREA)[:,:,::-1] for im in frames])
    x=torch.as_tensor(imgs,device='cuda')/255.
    x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,3,1,2).contiguous()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        res=net(x[None],ref_view_strategy='first')
    def array(k):
        a=res[k][0].float().cpu().numpy()
        if not np.isfinite(a).all():
            raise FloatingPointError(k)
        return a
    depth,conf,K,ex=[array(k) for k in ['depth','depth_conf','intrinsics','extrinsics']]
    K[:,0]*=640/width
    K[:,1]*=440/height
    E=np.tile(np.eye(4,dtype='f'),(len(frames),1,1))
    E[:,:3]=ex[:,:3]
    def up(a):
        return np.stack([cv2.resize(v.squeeze(),(640,440)) for v in a])
    return up(depth),up(conf),K,np.linalg.inv(E)

def clip_features(net,src,dest,chunk=10):
    frames=np.load(src/'front.npy',mmap_mode='r')
    n=len(frames)
    pred=np.zeros((n,440,640),np.float32)
    quality=np.zeros_like(pred)
    K=np.zeros((n,3,3),np.float32)
    weights=np.zeros(n,np.float32)
    rel=np.tile(np.eye(4,dtype='f'),(n,1,1))
    for start in range(0,n-1,chunk-3):
        end=min(start+chunk,n)
        z,conf,intr,poses=predict(net,frames[start:end])
        if start:
            old=pred[start:start+3]/weights[start:start+3,None,None]
            ratio=old[:,220:390,144:496]/np.maximum(.001,z[:3,220:390,144:496])
            factor=np.median(ratio)
            z*=factor
            poses[:,:3,3]*=factor
        for j in range(end-start):
            k=j+start
            wt=min(3,j+1,end-k)
            K[k]+=intr[j]*wt
            pred[k]+=z[j]*wt
            quality[k]+=conf[j]*wt
            weights[k]+=wt
            if j and (not start or j>1):
                rel[k]=np.linalg.inv(poses[j-1])@poses[j]
        if end==n:break
    assert (weights>0).all()
    K/=weights[:,None,None]
    print('median fx fy',np.median(K[:,0,0]),np.median(K[:,1,1]),'adjacent dz',np.median(rel[1:,2,3]))
    np.savez(dest/'da3.npz',depth=pred/weights[:,None,None],conf=quality/weights[:,None,None],K=K,delta=rel)

def rig_diagnostic(net,src,dest):
    from rvr.geometry.road_cameras import rig_yaw_check
    names=['front','right_pillar','right_repeater','back','left_repeater','left_pillar']
    cams={k:np.load(src/(k+'.npy'),mmap_mode='r') for k in names if (src/(k+'.npy')).exists()}
    samples=[]
    for i in np.linspace(18,min(map(len,cams.values()))-1,5,dtype=int):
        _,_,K,T=predict(net,[a[i] for a in cams.values()])
        samples.append((K,np.linalg.inv(T[0])@T))
    K,T=map(np.stack,zip(*samples))
    yaw=np.rad2deg(np.arctan2(T[:,:,0,2],T[:,:,2,2]))
    print('proposed rig yaw (degrees, check before use)',np.round(yaw,1))
    report=rig_yaw_check(list(cams),yaw)
    (dest/'rig_check.json').write_text(json.dumps(report,indent=2))
    np.savez(dest/'rig_candidates.npz',cameras=list(cams),K=K,relative=T,yaw=yaw)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('clips',nargs='+')
    ap.add_argument('--root',type=Path,default=Path('tmp/tesla/v3'))
    ap.add_argument('--chunk',type=int,default=10)
    ap.add_argument('--models',type=Path,help='Reuse local checkpoints and dependencies')
    a=ap.parse_args()
    if a.chunk<5:ap.error('chunk must be >=5')
    torch.manual_seed(42)
    net=load((a.models or a.root).resolve())
    for clip in a.clips:
        src=a.root.parent/'v2'/clip
        dest=a.root/clip
        dest.mkdir(exist_ok=True,parents=True)
        start=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        clip_features(net,src,dest,a.chunk)
        print(clip,round(time.monotonic()-start,2),'s',round(torch.cuda.max_memory_allocated()/2**20),'MiB')
        rig_diagnostic(net,src,dest)

if __name__=='__main__':main()
