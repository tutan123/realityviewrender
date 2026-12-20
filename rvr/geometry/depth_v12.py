"""Same-grid held-out LiDAR depth checks on two nuScenes mini validation scenes."""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from rvr.data.nuscenes_mini import Index,VALID
from rvr.official.official_v12 import upstream

SIZE=(504,294)


def lidar_grid(points,lidar_to_front,K,shape):
    q=points@lidar_to_front[:3,:3].T+lidar_to_front[:3,3]
    q=q[(q[:,2]>2)&(q[:,2]<75)]
    uv=q@K.T
    u,v=np.rint(uv[:,:2]/uv[:,2:]).astype('i').T
    h,w=shape
    inside=(u>=0)&(u<w)&(v>=0)&(v<h)
    z=np.full(shape,np.inf,'f')
    np.minimum.at(z,(v[inside],u[inside]),q[inside,2])
    return np.where(np.isfinite(z),z,0)


def prepare(root,out):
    db=Index(root)
    w,h=SIZE
    for key in VALID:
        groups=db.bundle(key,117)
        for i in [8,28,48,68,88,108]:
            g=groups[i]
            src=np.stack([cv2.resize(cv2.imread(str(db.path(r))),(w,h),interpolation=cv2.INTER_AREA)
                          for r in g[:-1]])[:,:,:,::-1]
            K=np.stack([np.diag([w/r['width'],h/r['height'],1])@
                        np.asarray(db.cal[r['calibrated_sensor_token']]['camera_intrinsic'])
                        for r in g[:-1]]).astype('f')
            poses=np.stack([db.sensor(r) for r in g[:-1]])
            points=np.fromfile(db.path(g[-1]),dtype='<f4').reshape(-1,5)[:,:3]
            z=lidar_grid(points,np.linalg.inv(poses[0])@db.sensor(g[-1]),K[0],(h,w))
            moving=db.motion(key,g[0]['timestamp'],poses[0],K[0],w,h)
            static=(z>0)&~cv2.dilate(moving.astype('uint8'),None,iterations=2).astype(bool)
            # Hold back entire 16px cells to limit leakage between adjacent returns.
            y,x=np.indices((h,w))
            test=((x//16+3*(y//16)+i)%5==0)&static
            np.savez(out/f'case-{key}-{i:03d}.npz',rgb=src,K=K,poses=(np.linalg.inv(poses[0])@poses).astype('f'),
                     lidar=z,train=static&~test,test=test)


def load(a,*,all_views=False):
    import torch
    if a.mode=='pi3x':
        root=a.pi3_root.resolve()
        sys.path.insert(0,str(root))
        from pi3.models.pi3x import Pi3X
        from realityview.preprocessing.pi3x import predict
        # No depth hints are supplied here. Keep that encoder on the CPU.
        # Leave point, metric, confidence and camera heads in fp32.
        if a.compact:
            from safetensors import safe_open
            from transformers.integrations.accelerate import init_empty_weights
            config=json.loads((a.pi3_weights/'config.json').read_text())
            if config.get('use_multimodal') is not True:
                raise ValueError('This comparison requires Pi3X with camera priors')
            with init_empty_weights():
                model=Pi3X(use_multimodal=True)
            # On Windows the torch storage backend can fail past the 4 GiB
            # boundary. Read the fp32 tensors sequentially via NumPy instead.
            half={f'{name}.{key}' for name,layer in model.named_modules()
                  if name.startswith(('encoder.','decoder.')) and isinstance(layer,torch.nn.Linear)
                  for key,_ in layer.named_parameters(recurse=False)}
            state={}
            with safe_open(str(a.pi3_weights/'model.safetensors'),framework='numpy') as reader:
                for key in reader.offset_keys():
                    weight=torch.from_numpy(reader.get_tensor(key))
                    if not key.startswith('depth_encoder.'):
                        weight=weight.to('cuda',dtype=torch.bfloat16 if key in half else torch.float32)
                    state[key]=weight
            model.load_state_dict(state,strict=True,assign=True)
            print('Verified Pi3X layout:',len(state),'tensors',flush=True)
            del state
        else:
            model=Pi3X.from_pretrained(str(a.pi3_weights.resolve()),local_files_only=True).cuda()
        model.eval()
        def run(d):
            # Pi3X pins bf16 attention to Flash, absent in Windows torch builds.
            # Limit the fallback to the Pi3 attention module and this call.
            if torch.backends.cuda.is_flash_attention_available():
                z,conf,k=predict(model,d['rgb'],d['poses'],d['K'])
            else:
                from types import SimpleNamespace
                from unittest.mock import patch
                from pi3.models.layers import attention
                from torch.nn.attention import SDPBackend as B
                backends=SimpleNamespace(MATH=B.MATH,EFFICIENT_ATTENTION=B.EFFICIENT_ATTENTION,
                                         FLASH_ATTENTION=[B.EFFICIENT_ATTENTION,B.MATH])
                with patch.object(attention,'SDPBackend',backends):
                    z,conf,k=predict(model,d['rgb'],d['poses'],d['K'])
            if all_views:return z,conf,k
            return np.where(conf[0]>.1,z[0],0)
    elif a.mode=='da3':
        from rvr.geometry.da3_features import load as load_da
        model=load_da(a.da3_root)
        def run(d):
            x=torch.as_tensor(d['rgb'],device='cuda')/255.
            x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,3,1,2)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                result=model(x[None],ref_view_strategy='first')
            return result['depth'][0,0].squeeze().float().cpu().numpy()
    else:
        from rvr.geometry.moge_probe import SHA
        import hashlib
        from moge.model.v3 import MoGeModel
        with a.moge_weights.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:raise ValueError('Wrong MoGe weights')
        s=torch.load(a.moge_weights,weights_only=True,map_location='cpu')
        model=MoGeModel(**s['model_config'])
        model.load_state_dict(s['model'],strict=True)
        model.eval().cuda()
        def run(d):
            img=torch.from_numpy(d['rgb'][0]).cuda().permute(2,0,1).float()/255.
            return model.infer(img,num_tokens=1200,refine_steps=3)['depth'].float().cpu().numpy()
    return run


def predict_all(a):
    import torch
    cases=sorted(a.out.glob('case-*.npz'))
    if not cases:raise ValueError('Run depth_v12.py prepare before inference')
    torch.manual_seed(42)
    torch.set_num_threads(3)
    run=load(a)
    times=[]
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for file in cases:
            with np.load(file) as f:d={k:f[k] for k in ('rgb','K','poses')}
            torch.cuda.synchronize()
            start=time.perf_counter()
            z=run(d)
            times.append(time.perf_counter()-start)
            if z.shape!=SIZE[::-1]:raise ValueError(z.shape)
            print(file.stem,round(times[-1],3),flush=True)
            np.save(a.out/(file.stem.replace('case-',a.mode+'-')+'.npy'),z)
    (a.out/(a.mode+'.json')).write_text(json.dumps(dict(seconds=times,peak_mib=torch.cuda.max_memory_allocated()/2**20)))


def assess(out):
    from realityview.preprocessing.alignment import knn_fit,edges
    names=['da3','moge','pi3x']
    rows=[]
    for p in sorted(out.glob('case-*.npz')):
        with np.load(p) as f:z,train,test=[f[k] for k in ('lidar','train','test')]
        pred={k:np.load(out/(p.stem.replace('case-',k+'-')+'.npy')) for k in names}
        masks={k:np.isfinite(d)&(d>1e-4) for k,d in pred.items()}
        common=np.logical_and.reduce(list(masks.values()))
        y,x=np.where(common&train)
        held=test&common
        if len(x)<32 or held.sum()<10:raise ValueError('Insufficient common support')
        row=dict(case=p.stem[5:],train=len(x),held=int(held.sum()),available=int(test.sum()))
        for k,d in pred.items():
            valid=masks[k]
            scale=np.median(z[y,x]/d[y,x])
            raw=np.where(valid,d,0)
            edge=edges(raw[None],valid[None])[0]
            corrected,_=knn_fit(raw,x,y,z[y,x],valid,edge,queries=np.where(held))
            def error(a):return round(float(np.abs(a[held]/z[held]-1).mean()),6)
            row[k]=dict(median_scale=float(scale),scaled=error(raw*scale),knn=error(corrected),
                        support=float(valid[test].mean()))
        rows.append(row)
    if not rows:raise ValueError('No prepared cases to assess')
    report=dict(frames=rows,models={})
    for k in names:
        timings=out/(k+'.json')
        report['models'][k]=dict(**{m:float(np.average([r[k][m] for r in rows],
                                   weights=[r['held'] for r in rows])) for m in ['scaled','knn']},
                                  **(json.loads(timings.read_text()) if timings.exists() else {}))
    print({k:(v['scaled'],v['knn']) for k,v in report['models'].items()})
    (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','da3','moge','pi3x','assess'])
    p.add_argument('--official',type=Path)
    p.add_argument('--out',type=Path,default=Path('tmp/v12/depth'))
    p.add_argument('--mini',type=Path,default=Path('tmp/v9/mini'))
    p.add_argument('--pi3-root',type=Path,default=Path('tmp/v12/Pi3'))
    p.add_argument('--pi3-weights',type=Path,default=Path('tmp/v12/Pi3X'))
    p.add_argument('--compact',action='store_true')
    p.add_argument('--da3-root',type=Path,default=Path('tmp/tesla/v3'))
    p.add_argument('--moge-weights',type=Path,default=Path('tmp/tesla/v4/moge/model.pt'))
    a=p.parse_args()
    cv2.setNumThreads(2)
    a.out.mkdir(exist_ok=True,parents=True)
    if a.mode in ('pi3x','assess'):
        if not a.official:p.error('--official required for Pi3X and depth correction')
        upstream(a.official)
    if a.mode=='prepare':prepare(a.mini,a.out)
    elif a.mode=='assess':assess(a.out)
    else:predict_all(a)
