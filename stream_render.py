"""Window-wise Wan VAE and reusable DriveRender session. Targets diffusers 0.36.0."""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import cv2
import torch
from infer import ROOT, DTYPE, Renderer, get_data, get_text, encode, load_vae, scale_params, schedule, parser
from geometry import pack_masks, window_rays

class CausalVideo:
    """Two independent causal states. Reference-image encode() clears the VAE's own caches."""
    def __init__(self,vae):
        if vae.use_tiling or getattr(vae.config,'patch_size',None):
            raise ValueError('Use the untiled Wan 2.1 VAE')
        self.vae=vae
        self.mean,self.std=scale_params(vae)
        vae.clear_cache()
        self.enc=[None]*len(vae._enc_feat_map)
        self.dec=[None]*len(vae._feat_map)
        self.first_enc=self.first_dec=True

    def push(self,frames):
        if len(frames)%4!=int(self.first_enc) or not len(frames):
            raise ValueError('First block requires 4k+1 frames and subsequent blocks require 4k')
        x=torch.from_numpy(np.ascontiguousarray(frames)).cuda().permute(3,0,1,2)[None]
        x=(x.float()/127.5-1).to(DTYPE)
        features=[]
        start=0
        while start<len(frames):
            end=start+(1 if self.first_enc else 4)
            features.append(self.vae.encoder(x[:,:,start:end],feat_cache=self.enc,feat_idx=[0]))
            self.first_enc=False
            start=end
        mean=self.vae.quant_conv(torch.cat(features,dim=2)).chunk(2,1)[0]
        return (mean.float()-self.mean)/self.std

    def pull(self,z):
        x=self.vae.post_quant_conv((z*self.std+self.mean).to(DTYPE))
        out=[]
        for i in range(x.shape[2]):
            out.append(self.vae.decoder(x[:,:,i:i+1],feat_cache=self.dec,feat_idx=[0],first_chunk=self.first_dec))
            self.first_dec=False
        f=torch.cat(out,2)[0].float()
        if not torch.isfinite(f).all():
            raise FloatingPointError('Non-finite decoded frame')
        return ((f.clamp(-1,1)+1)*127.5).round().byte().permute(1,2,3,0).cpu().numpy()

class Session:
    def __init__(self,steps):
        start=time.perf_counter()
        self.opts=parser().parse_args(['--steps',str(steps)])
        self.vae=load_vae()
        self.text=get_text(self.opts.text)
        self.net=Renderer.load(ROOT/f'1.3b_{steps}step.safetensors')
        self.loads=time.perf_counter()-start
        print('resident load',round(self.loads,3))

    @torch.inference_mode()
    def render(self,src,dst,seed=42):
        opts=self.opts
        opts.scene=Path(src)
        d=get_data(opts)
        n,h,w=d['valid'].shape
        rng=torch.Generator(device='cuda').manual_seed(seed)
        hist=torch.randn((1,16,3,h//8,w//8),device='cuda',dtype=DTYPE,generator=rng)
        codec=CausalVideo(self.vae)
        dst=Path(dst)
        dst.parent.mkdir(parents=True,exist_ok=True)
        out=cv2.VideoWriter(str(dst),cv2.VideoWriter_fourcc(*'mp4v'),opts.fps,(w,h))
        if not out.isOpened():
            raise OSError(dst)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        timeline=[]
        try:
            for i in range((n+3)//20):
                first=max(0,20*i-3)
                stop=20*i+17
                geo=codec.push(d['warp'][first:stop])
                # For a continuation block, remove the duplicate latent group for frame zero.
                off=first-1 if i else first
                packed=pack_masks(d['valid'][off:stop],d['motion'][off:stop])
                mask=torch.from_numpy(packed[:,:,-5:]).to('cuda',DTYPE)
                ref=[first,stop-1]
                refs=torch.cat([encode(self.vae,d['rgb'][j:j+1]) for j in ref],2)
                rays=torch.from_numpy(window_rays(d,i*5,ref,False)).to('cuda',DTYPE)
                z=torch.randn(geo.shape,dtype=DTYPE,device='cuda',generator=rng)
                z=self.net.sample(hist,z,geo,mask,refs,self.text,rays,schedule(opts),opts.camera,False)
                hist=z[:,:,-3:].contiguous()
                chunk=codec.pull(z)
                if len(chunk)!=stop-first:
                    raise ValueError('Unexpected frame count')
                for f in chunk:
                    out.write(cv2.cvtColor(f,cv2.COLOR_RGB2BGR))
                timeline.append(round(time.perf_counter()-start,3))
                print('chunk',i,'frames',stop,'elapsed',timeline[-1])
        finally:
            out.release()
            self.vae.clear_cache()
        cap=cv2.VideoCapture(str(dst))
        try:
            if sum(cap.grab() for _ in range(n+1))!=n:
                raise RuntimeError(f'Incomplete file: {dst}')
        finally:
            cap.release()
        stats=dict(steps=opts.steps,seed=seed,frames=n,fps=opts.fps,load_seconds=self.loads,
                   chunk_ready_seconds=timeline,peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
        dst.with_suffix('.json').write_text(json.dumps(stats,indent=2))
        return stats

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('scenes',nargs='+',type=Path)
    cli.add_argument('--steps',type=int,default=2,choices=[2,4])
    cli.add_argument('--seed',type=int,default=42)
    cli.add_argument('--name',default='stream')
    a=cli.parse_args()
    outputs=[s.with_name(s.stem+'_'+a.name+'.mp4') for s in a.scenes]
    if len(set(outputs))!=len(outputs):
        cli.error('duplicate output paths')
    session=Session(a.steps)
    for s,out in zip(a.scenes,outputs):
        session.render(s,out,a.seed)
