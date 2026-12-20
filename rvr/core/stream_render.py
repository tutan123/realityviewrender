"""Window-wise Wan VAE and reusable DriveRender session. Targets diffusers 0.36.0."""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import cv2
import torch
from infer import ROOT, DTYPE, Renderer, get_data, get_text, encode, load_vae, scale_params, schedule, parser
from rvr.core.geometry import pack_masks, window_rays

def windows(frames, length):
    """Yield first latent, first RGB frame and exclusive RGB stop for a Wan stream."""
    if length not in (1,3,5) or frames<1 or (frames+3)%(4*length):
        raise ValueError('Choose 1, 3 or 5 latents dividing the clip without padding')
    for j in range(0,(frames+3)//4,length):
        yield j,max(0,4*j-3),4*(j+length)-3

def resize_scene(d, size):
    """Downsample prepared conditions together, keeping both cameras' field of view."""
    _,h,w=d['valid'].shape
    if size is None or size==(w,h):
        return d
    width,height=size
    if width%16 or height%16 or not (0<width<=w and 0<height<=h):
        raise ValueError('Use positive multiples of 16 no larger than the source')
    def area(x):
        return cv2.resize(x,size,interpolation=cv2.INTER_AREA)
    result=dict(d)
    result['rgb']=np.stack([area(im) for im in d['rgb']])
    if 'target_depth' in d:
        result['target_depth']=np.stack([cv2.resize(z,size,interpolation=cv2.INTER_NEAREST)
                                         for z in d['target_depth']])
    for k in ('K','target_K'):
        result[k]=np.diag([width/w,height/h,1]).astype('f') @ d[k]
    warp,valid,motion=[],[],[]
    for im,mask,moving in zip(d['warp'],d['valid'],d['motion']):
        weight=area(mask.astype('f'))
        keep=weight>=.5
        rgb=area(im.astype('f')*mask[...,None])/np.maximum(weight[...,None],1e-6)
        rgb[~keep]=0
        warp.append(rgb.round().clip(0,255).astype('uint8'))
        valid.append(keep)
        motion.append(keep & (area((moving*mask).astype('f'))>=.5*weight))
    result.update(warp=np.stack(warp),valid=np.stack(valid),motion=np.stack(motion))
    return result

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
    def __init__(self,steps,tiny_root=None,tiny_only=False,compact=None):
        start=time.perf_counter()
        self.opts=parser().parse_args(['--steps',str(steps)])
        if compact and (steps!=2 or not tiny_only):raise ValueError('Packed V10 requires a tiny-only session')
        if tiny_only and not tiny_root:
            raise ValueError('Specify the TAEW2.1 directory')
        self.vae=None if tiny_only else load_vae()
        self.tiny=None
        if tiny_root:
            from rvr.core.tiny_wan import load_tiny
            self.tiny=load_tiny(tiny_root)
        self.text=get_text(self.opts.text)
        if compact:
            from rvr.training.pack_student import load_compact
            self.net=load_compact(compact)
            self.student=Path(compact).name
        else:self.net=Renderer.load(ROOT/f'1.3b_{steps}step.safetensors')
        self.loads=time.perf_counter()-start
        print('resident load',round(self.loads,3))

    @torch.inference_mode()
    def render(self,src,dst,seed=42,*,size=None,one_pass=False,profile=False,
               variant='baseline',on_chunk=None,codec_mode='wan',teacher_out=None,length=5,on_latent=None):
        opts=self.opts
        if hasattr(self,'student'):
            cfg=self.net.student_config
            if cfg['window_latents']!=5:
                raise ValueError('For a V14 causal adapter use short_window.Predictor')
            if (not one_pass or length!=5 or variant!=cfg['variant'] or codec_mode!=cfg['codec']
                    or teacher_out is not None):
                raise ValueError('Run the installed student with its declared one-step configuration')
        opts.scene=Path(src)
        d=resize_scene(get_data(opts),size)
        n,h,w=d['valid'].shape
        segments=list(windows(n,length))
        sigmas=[1.,0.] if one_pass else schedule(opts)
        if teacher_out is not None:
            if one_pass or variant!='baseline' or codec_mode!='wan' or length!=5:
                raise ValueError('Teacher export requires the unmodified multi-step Wan baseline')
            from rvr.training.teacher_pairs import TeacherPairs
            pairs=TeacherPairs(teacher_out,opts.steps,seed,sigmas,opts.camera)
        rng=torch.Generator(device='cuda').manual_seed(seed)
        hist=torch.randn((1,16,3,h//8,w//8),device='cuda',dtype=DTYPE,generator=rng)
        if codec_mode not in ('wan','decode','tiny'):
            raise ValueError('Expected wan, decode or tiny')
        if codec_mode!='wan' and self.tiny is None:
            raise ValueError('Specify the TAEW2.1 directory')
        if codec_mode!='tiny' and self.vae is None:
            raise ValueError('This session has no Wan VAE')
        if codec_mode!='wan':
            from rvr.core.tiny_wan import TinyVideo
            tiny=TinyVideo(self.tiny)
        encoder=tiny if codec_mode=='tiny' else CausalVideo(self.vae)
        decoder=encoder if codec_mode=='wan' else tiny
        out=None
        if dst is not None:
            dst=Path(dst)
            dst.parent.mkdir(parents=True,exist_ok=True)
            out=cv2.VideoWriter(str(dst),cv2.VideoWriter_fourcc(*'mp4v'),opts.fps,(w,h))
            if not out.isOpened():
                raise OSError(dst)
        elif on_chunk is None:
            raise ValueError('An in-memory render needs a frame callback')
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        timeline=[]
        events=[]
        def mark(name):
            if profile:
                event=torch.cuda.Event(enable_timing=True)
                event.record()
                events.append((name,event))
        try:
            for i,(j,first,stop) in enumerate(segments):
                mark('start')
                geo=encoder.push(d['warp'][first:stop])
                mark('warp_encode')
                # For a continuation block, remove the duplicate latent group for frame zero.
                off=first-1 if i else first
                packed=pack_masks(d['valid'][off:stop],d['motion'][off:stop])
                mask=torch.from_numpy(packed[:,:,-length:]).to('cuda',DTYPE)
                ref=[first,stop-1]
                mark('masks')
                if codec_mode=='tiny':
                    refs=encoder.reference(d['rgb'][ref])
                else:
                    refs=torch.cat([encode(self.vae,d['rgb'][k:k+1]) for k in ref],2)
                mark('ref_encode')
                rays=torch.from_numpy(window_rays(d,j,ref,False,length)).to('cuda',DTYPE)
                noise=torch.randn(geo.shape,dtype=DTYPE,device='cuda',generator=rng)
                mark('rays_noise')
                z=self.net.sample(hist,noise,geo,mask,refs,self.text,rays,sigmas,opts.camera,False,variant)
                mark('dit')
                if on_latent is not None:on_latent(z)
                if teacher_out is not None:
                    pairs.write(i,hist,noise,geo,mask,refs,self.text,rays,z)
                    mark('export')
                hist=(z if length>=3 else torch.cat((hist,z),2))[:,:,-3:].contiguous()
                chunk=decoder.pull(z)
                mark('decode')
                if len(chunk)!=stop-first:
                    raise ValueError('Unexpected frame count')
                if out is not None:
                    for f in chunk:
                        out.write(cv2.cvtColor(f,cv2.COLOR_RGB2BGR))
                timeline.append(round(time.perf_counter()-start,3))
                if on_chunk is not None:
                    on_chunk(first,chunk)
                print('chunk',i,'frames',stop,'elapsed',timeline[-1])
        finally:
            if out is not None:out.release()
            if self.vae is not None:
                self.vae.clear_cache()
        seconds=time.perf_counter()-start
        if dst is not None:
            cap=cv2.VideoCapture(str(dst))
            try:
                if sum(cap.grab() for _ in range(n+1))!=n:
                    raise RuntimeError(f'Incomplete file: {dst}')
            finally:
                cap.release()
        stats=dict(steps=opts.steps,seed=seed,frames=n,fps=opts.fps,load_seconds=self.loads,
                   chunk_ready_seconds=timeline,peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
        stats.update(gpu=torch.cuda.get_device_name(),width=w,height=h,variant=variant,codec=codec_mode,
                     teacher_export=teacher_out is not None,window_latents=length,
                     chunk_frame_counts=[stop-first for _,first,stop in segments],
                     sigmas=sigmas,nfe=len(sigmas)-1,seconds=round(seconds,4),
                     generated_fps=round(n/seconds,4))
        if hasattr(self,'endpoint_head'):stats['endpoint_head']=self.endpoint_head
        if hasattr(self,'student'):
            stats.update(student=self.student,student_config=self.net.student_config,
                         active_dit_parameters=sum(p.numel() for p in self.net.parameters()),
                         active_dit_buffers=sum(t.numel() for t in self.net.buffers()),
                         active_codec_parameters=sum(p.numel() for p in
                            (self.tiny if codec_mode=='tiny' else self.vae).parameters()))
        if profile:
            torch.cuda.synchronize()
            stages={}
            for (_,prev),(name,event) in zip(events,events[1:]):
                if name!='start':
                    stages.setdefault(name,[]).append(round(prev.elapsed_time(event)/1000,5))
            stats['stage_seconds']=stages
            stats['stage_totals']={k:round(sum(v),4) for k,v in stages.items()}
            print('profile',stats['stage_totals'],'generated fps',stats['generated_fps'])
        if dst is not None:dst.with_suffix('.json').write_text(json.dumps(stats,indent=2))
        return stats

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('scenes',nargs='+',type=Path)
    cli.add_argument('--steps',type=int,default=2,choices=[2,4])
    cli.add_argument('--seed',type=int,default=42)
    cli.add_argument('--name',help='Output suffix. Defaults to stream plus any experimental options')
    cli.add_argument('--size',nargs=2,type=int,metavar=('W','H'))
    cli.add_argument('--profile',action='store_true')
    cli.add_argument('--one-pass',action='store_true',help='Diagnostic only. Skip remaining steps of the selected checkpoint')
    cli.add_argument('--endpoint-head',type=Path,help='Apply a fitted output layer from fit_endpoint.py to the one-step experiment')
    cli.add_argument('--student',type=Path,help='V9/V10 adapter. Selects its trained sampler, codec and token layout')
    cli.add_argument('--compact',type=Path,help='Packed V10, no base DiT or Wan VAE required')
    cli.add_argument('--variant',choices=['baseline','last','thin','thin-all'],default='baseline')
    cli.add_argument('--codec',choices=['wan','decode','tiny'],default='wan')
    cli.add_argument('--tiny-root',type=Path)
    cli.add_argument('--teacher-out',type=Path,help='New local folder to export full baseline training pairs')
    cli.add_argument('--window-latents',type=int,choices=[1,3,5],default=5,
                     help='Experimental shorter output blocks. Must divide the clip latent count')
    a=cli.parse_args()
    if a.student or a.compact:
        from rvr.core.student import metadata,attach,config
        if a.student and a.compact:cli.error('Pick just one checkpoint type')
        cfg=metadata(a.student) if a.student else config('v10')
        if (a.steps!=2 or a.endpoint_head or a.teacher_out or a.variant!='baseline'
                or a.codec!='wan' or a.window_latents!=5):
            cli.error('Use --student by itself with the two-step base and default layout')
        a.one_pass=True
        a.variant=cfg['variant']
        a.codec=cfg['codec']
    if a.endpoint_head:
        if a.steps!=2 or a.variant!='baseline' or a.codec!='wan' or a.window_latents!=5:
            cli.error('The fitted head requires two-step weights, baseline, Wan and five latent frames')
        a.one_pass=True
    if a.name is None:
        tags=['stream']
        if a.size:
            tags.append('x'.join(map(str,a.size)))
        if a.codec!='wan':
            tags.append(a.codec)
        if a.variant!='baseline':
            tags.append(a.variant)
        if a.window_latents!=5:
            tags.append(f'w{a.window_latents}')
        if a.student or a.compact:
            tags.append(cfg['version'])
        elif a.endpoint_head:
            tags.append('fitted')
        elif a.one_pass:
            tags.append('direct')
        a.name='_'.join(tags)
    outputs=[s.with_name(s.stem+'_'+a.name+'.mp4') for s in a.scenes]
    if len(set(outputs))!=len(outputs):
        cli.error('duplicate output paths')
    if a.codec!='wan' and not a.tiny_root:
        cli.error('--tiny-root is required with decode/tiny')
    if a.teacher_out and (len(a.scenes)!=1 or a.one_pass or a.variant!='baseline' or a.codec!='wan' or a.window_latents!=5):
        cli.error('Teacher export requires one scene and the unmodified multi-step Wan baseline')
    session=Session(a.steps,a.tiny_root,a.codec=='tiny',a.compact)
    if a.student:attach(session,a.student)
    if a.endpoint_head:
        from rvr.training.fit_endpoint import install_head
        install_head(session.net,a.endpoint_head)
        session.endpoint_head=a.endpoint_head.name
    for s,out in zip(a.scenes,outputs):
        session.render(s,out,a.seed,size=tuple(a.size) if a.size else None,profile=a.profile,
                       one_pass=a.one_pass,variant=a.variant,codec_mode=a.codec,teacher_out=a.teacher_out,
                       length=a.window_latents)
