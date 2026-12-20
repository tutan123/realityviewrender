"""Optional post-decode guard for chase scenes with synchronized motion masks.

Inputs are RGB. Requires current-time object support from upstream geometry.
Never transfers colors between frames, cameras or disconnected objects.
"""
import cv2
import numpy as np

from rvr.live.refine_v11 import gray


def chroma(x):
    return np.max(x,2)-np.min(x,2)


def guard(rgb,warp,valid,motion):
    h,w=rgb.shape[:2]
    if (warp.shape!=rgb.shape or rgb.shape!=(h,w,3) or valid.shape!=(h,w)
            or motion.shape!=valid.shape or warp.dtype!=np.uint8 or rgb.dtype!=np.uint8):
        raise ValueError('Expected matching RGB uint8 frames and two masks')
    sy,sx=np.ogrid[:h,:w]
    edge=np.minimum(sx,w-1-sx)/w
    corner=(sy<h/3)&(edge<.25)
    side=(sy>=h*.22)&(sy<h*.8)&(edge<.4)
    valid=valid.astype(bool)
    moving=motion.astype(bool)
    # Feather static corrections within *observed* corners. Reject edges and
    # large local disagreements instead of projecting through a disocclusion.
    static=cv2.erode((valid&~moving).astype('uint8'),None,iterations=2)>0
    err=cv2.blur(cv2.absdiff(warp,rgb),(5,5)).max(2).astype('f')
    fade=np.clip(1-err/52,0,1)
    # Only the current frame's dense, interior moving points can contribute
    # during handoff. Keep the central ego vehicle and silhouette unchanged.
    interior=cv2.erode((valid&moving).astype('uint8'),None,iterations=2)>0
    vehicle=interior&side
    alpha=(.58*corner*static+.46*vehicle)*fade
    out=rgb.astype('f')+alpha[:,:,None]*(warp.astype('f')-rgb)
    # Guard unsupported edge hues. Preserve nearby measured color, bright
    # lights, moving masks and all measured pixels in this pass.
    sat=chroma(rgb).astype('f')
    observed=cv2.dilate(np.where(valid,chroma(warp),0).astype('uint8'),None,iterations=8)
    protect=cv2.dilate(moving.astype('uint8'),None,iterations=3)>0
    holes=(corner|(side&(edge<.18)))&~valid&~protect
    holes&=(rgb.max(2)<222)&(rgb.min(2)<155)
    amount=np.clip((sat-np.maximum(26.,observed.astype('f')+10))/np.maximum(1,sat),0,.72)
    amount*=holes
    out+=amount[:,:,None]*(gray(rgb)[:,:,None].astype('f')-out)
    return out.round().clip(0,255).astype('uint8'),dict(
        corners=static&corner,vehicles=vehicle,holes=holes)


def audit(frames,d):
    if len(frames)!=len(d['warp']):raise ValueError('Unmatched stream')
    output=[]
    counts={k:[0,0,0] for k in ('corners','vehicles','holes')}
    for i,x in enumerate(frames):
        warp=d['warp'][i]
        y,masks=guard(x,warp,d['valid'][i],d['motion'][i])
        for k,m in masks.items():
            totals=counts[k]
            totals[0]+=int(m.sum())
            for j,z in enumerate([x,y],1):
                if k=='holes':
                    totals[j]+=int((chroma(z)[m]>55).sum())
                else:
                    totals[j]+=int(cv2.absdiff(z,warp)[m].sum())
        output.append(y)
    metrics={k:dict(pixels=n,before=a/(3*n) if n else None,after=b/(3*n) if n else None)
             for k,(n,a,b) in counts.items() if k!='holes'}
    n,a,b=counts['holes']
    metrics['unobserved_chroma_gt55']=dict(pixels=n,before=a,after=b)
    return np.stack(output),metrics


if __name__=='__main__':
    import json
    from pathlib import Path
    from rvr.core.stream_render import resize_scene
    folder=Path('output/v14/guards')
    folder.mkdir(parents=True,exist_ok=True)
    scores={}
    for scene in ['local-full','local-proxy','passing-full','dawn-all']:
        raw=np.load(f'output/v12/next/{scene}.npy')
        with np.load(f'tmp/v12/scenes/{scene}/scene.npz') as file:
            data=resize_scene(dict(file),(320,192))
        with np.load(f'tmp/v12/scenes/{scene}/support.npz') as support:
            synthetic=support['ego']|support.get('proxy',False)
            exclude=np.stack([cv2.resize(m.astype('f'),(320,192),
                                           interpolation=cv2.INTER_AREA)>0 for m in synthetic])
            data['valid']&=~exclude
            data['motion']|=exclude
        result,scores[scene]=audit(raw,data)
        np.save(folder/scene,result)
        print(scene,scores[scene])
    (folder/'scores.json').write_text(json.dumps(scores,indent=2,allow_nan=False))
