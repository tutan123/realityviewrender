"""V14 causal student. Each call accepts one new frame or four ending *now*.

Only the last decoded frame of a group is a current-time prediction. Earlier
frames are retrospective reconstruction and are never used for live display.
"""
import argparse
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from rvr.training.fit_endpoint import ResidualFit, pack_output
from rvr.core.geometry import pack_masks, window_rays
from infer import DTYPE
from rvr.core.stream_render import Session, resize_scene, windows
from rvr.core.student import metadata, prepare, write_adapter, attach
from rvr.training.teacher_pairs import load_pair
from rvr.core.tiny_wan import TinyVideo
from rvr.training.train_student import Tail, capture, train_epochs, training_set, unpatchify


def last_three(history, z):
    return torch.cat([history, z.detach()], 2)[:, :, -3:].contiguous()


def current_inputs(d, i, still=False):
    # End at 4*i. The model never sees a reference beyond this timestamp.
    end = i*4
    if i < 0 or end >= len(d['valid']):
        raise ValueError('Missing current observation')
    ref = [max(0, end-4), end]
    sl = slice(end if still else ref[0], end+1)
    masks = pack_masks(d['valid'][sl], d['motion'][sl])[:, :, -1:]
    rays = window_rays(d, i, ref, False, 1)
    return d['warp'][end if still else max(0,end-3):end+1], d['rgb'][ref], masks, rays


@torch.no_grad()
def encode(codec, d, i, noise, text, still):
    warp, refs, masks, rays = current_inputs(d, i, still)
    if still:
        encoded = codec.reference(np.concatenate([warp,refs]))
        geo, ref = encoded.split([1,2],dim=2)
    else:
        geo, ref = codec.push(warp), codec.reference(refs)
    return dict(noise=noise, text=text, geometry=geo,
                refs=ref, mask=torch.from_numpy(masks).to(noise),
                rays=torch.from_numpy(rays).to(noise))


@torch.no_grad()
def collect(session, tail, clips, fit=None, still=False):
    examples = []
    for scene, src, folder, count in clips:
        codec = TinyVideo(session.tiny)
        with np.load(src) as raw:
            d = resize_scene(dict(raw),(320,192))
        if len(d['rgb']) != 20*count-3:
            raise ValueError('Teacher and scene length mismatch')
        for j in range(count):
            p = load_pair(folder, j, 'cuda')
            if j == 0:
                history = p['history']
            for sub in range(5):
                i = j*5+sub
                noise = p['noise'][:, :, sub:sub+1]
                target = p['terminal'][:, :, sub:sub+1]
                obs = encode(codec, d, i, noise, p['text'], still)
                h, ff, _ = capture(session.net, obs, history, 'thin')
                v = tail(h, ff)
                prediction = noise.float() - unpatchify(v, noise)
                if fit is not None:
                    delta = F.linear(F.linear(ff.float(), tail.a), tail.b)
                    x = tail.features(h.float()+tail.gate*delta)
                    fit.add(x,pack_output(prediction-target))
                if not still:
                    history = last_three(history,target if fit is not None else prediction)
                examples.append((h.cpu(), ff.cpu(), pack_output(noise.float()-target).cpu()))
        print('features', scene, len(examples), flush=True)
    return examples


def train(a):
    random.seed(1729)
    torch.manual_seed(1729)
    cfg = metadata(a.base)
    if cfg['version'] != 'v10':
        raise ValueError('Initialize from a V10 adapter')
    clips = training_set(a.data,None)
    session = Session(2,a.tiny,True)
    session.net.requires_grad_(False)
    session.tiny.requires_grad_(False)
    prepare(session.net,cfg)
    initial = load_file(str(a.base),device='cuda')
    tail = Tail(session.net,len(initial['a']))
    tail.load_state_dict({**tail.state_dict(), **initial})
    fit = ResidualFit(tail.weight.shape[1],tail.weight.shape[0])
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    examples = collect(session,tail,clips,fit,a.still)
    dw,db = fit.solve(1.)
    with torch.no_grad():
        tail.weight.add_(dw.cuda())
        tail.bias.add_(db.cuda())
    losses = train_epochs(tail,examples,4,.0004)
    loss2 = []
    if not a.still:
        recovery = collect(session,tail,clips)
        loss2 = train_epochs(tail,examples+recovery,2,.00015)
    if not all(torch.isfinite(p).all() for p in tail.parameters()):
        raise FloatingPointError('Invalid causal adapter')
    # This is V10 tensor layout, not the V10 five-latent inference protocol.
    cfg = dict(cfg, version='v14-still' if a.still else 'v14', window_latents=1,
               references='previous_and_current')
    write_adapter(a.out/'short.safetensors',cfg,dict(tail.named_parameters()))
    row = dict(windows=len(examples), seconds=time.perf_counter()-start, train=losses,
               recovery=loss2, peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (a.out/'train.json').write_text(json.dumps(row,indent=2,allow_nan=False))
    print(row)


class Predictor:
    def __init__(self,session,seed,h=192,w=320,still=None,matched=False,*,v15_noise=False):
        self.session = session
        version = session.net.student_config['version']
        self.still = version in ('v14-still','v16') if still is None else still
        if version!='v10' and version not in (('v14-still','v16') if self.still else ('v14',)):
            raise ValueError('Mismatched short-window adapter')
        self.codec = TinyVideo(session.tiny)
        self.pending = []
        self.template = None
        if v15_noise or version=='v16':
            if matched or (h,w)!=(192,320) or not self.still:
                raise ValueError('V15 noise requires the 320x192 current-geometry protocol')
            from rvr.training.v16_pairs import aligned_noise
            template, history = aligned_noise(seed)
            self.template = template.cuda()
            self.history = history.cuda()
            return
        self.rng = torch.Generator(device='cuda').manual_seed(seed)
        self.history = torch.randn((1,16,3,h//8,w//8),device='cuda',dtype=DTYPE,generator=self.rng)
        self.noise_length = 5 if matched else 1

    @torch.inference_mode()
    def push(self,d,i,*,events=None,zero_history_rays=False):
        if events is not None:events[0].record()
        net = self.session.net
        # For paired validation reproduce the offline RNG draw shape. Only
        # independent Gaussian noise is batched. No future inputs are read.
        if not self.pending:
            if self.template is not None:
                # Only noise is shared across windows. No future observation is prefetched.
                self.noise = self.template
            else:
                shape = list(self.history.shape)
                shape[2] = self.noise_length
                self.noise = torch.randn(shape,device='cuda',dtype=DTYPE,generator=self.rng)
            self.pending = list(self.noise.split(1,2))
        z = self.pending.pop(0).contiguous()
        p = encode(self.codec,d,i,z,self.session.text,self.still)
        if zero_history_rays:
            if not self.still:raise ValueError('Use only with fixed-noise history')
            # Mirror upstream WanModel.prepare_window. No pose is attached to history.
            spatial=(z.shape[3]//2)*(z.shape[4]//2)
            p['rays'][:,:self.history.shape[2]*spatial]=0
        if events is not None:events[1].record()
        pred = net.sample(self.history,z,p['geometry'],p['mask'],p['refs'],p['text'],
                          p['rays'],[1.,0.],'post',False,'thin')
        if not self.still:
            self.history = last_three(self.history,pred)
        if events is not None:events[2].record()
        rgb=self.codec.pull(pred)
        if events is not None:events[3].record()
        return pred,rgb


def evaluate(a):
    from rvr.evaluation.eval_dmd import fresh_view
    from rvr.data.nuscenes_mini import VALID
    from safetensors import safe_open
    from rvr.evaluation.eval_students import read_frames
    session = Session(2,a.tiny,True)
    base = session.net.requires_grad_(False)
    all_rows={}
    dest = a.out/'matched' if a.matched else a.out
    dest.mkdir(exist_ok=True)
    for arm,path in [('untrained',a.base),('short',a.out/'short.safetensors')]:
        session.net = fresh_view(base)
        attach(session,path)
        rows = all_rows[arm] = {}
        for name in VALID:
            folder = a.data/'valid'/name
            with safe_open(str(folder/'pairs/window_00000.safetensors'),framework='pt') as f:
                seed=int(f.metadata()['seed'])
            with np.load(folder/'scene.npz') as raw:
                d = resize_scene(dict(raw),(320,192))
            target = torch.cat([load_file(str(p))['terminal'] for p in sorted((folder/'pairs').glob('window_*.safetensors'))],2)
            engine = Predictor(session,seed,still=a.still,matched=a.matched)
            frames,latents,times=[],[],[]
            for i,_,_ in windows(len(d['warp']),1):
                start = time.perf_counter()
                pred,x = engine.push(d,i)
                times.append(time.perf_counter()-start)
                if a.matched and i%5==0:
                    offline = load_file(str(folder/f'pairs/window_{i//5:05d}.safetensors'))
                    if not torch.equal(engine.noise.cpu(),offline['noise']):
                        raise ValueError('Offline and student noise streams differ')
                frames.append(x)
                latents.append(pred.cpu())
            rgb = np.concatenate(frames)
            gt = read_frames(folder/'teacher.mp4',len(rgb))[:,:,:,::-1]
            err = (rgb[::4].astype('f')-gt[::4])
            mse = (torch.cat(latents,2)-target).square().mean((0,1,3,4))
            np.save(dest/(name+'-'+arm+'.npy'),rgb)
            rows[name]=dict(latent_mse=float(mse.mean()), last_five=float(mse[-5:].mean()),
                            current_mae=float(abs(err).mean()), steps=len(times),
                            median_ms=float(np.median(times)*1000), p95_ms=float(np.percentile(times,95)*1000))
            print(arm, name, rows[name], flush=True)
    (dest/'scores.json').write_text(json.dumps(all_rows,indent=2,allow_nan=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('output/v14/short'))
    parser.add_argument('--base',type=Path,default=Path('output/v10/v10.safetensors'))
    parser.add_argument('--data',type=Path,default=Path('tmp/v9/six'))
    parser.add_argument('--tiny',type=Path,default=Path('tmp/bench6/taehv'))
    parser.add_argument('--eval-only',action='store_true')
    parser.add_argument('--matched',action='store_true',help='Validate with exact teacher noise')
    parser.add_argument('--still',action='store_true',
                        help='Independent current geometry and fixed initial noise history')
    a=parser.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    if not a.eval_only:
        a.out.mkdir(exist_ok=False,parents=True)
        train(a)
        torch.cuda.empty_cache()
    evaluate(a)
