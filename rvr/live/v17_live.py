"""Paced causal replay. A single serial GPU consumer reads an overwrite-only mailbox."""
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from time import perf_counter as now, time

from aiohttp import WSMsgType
import cv2
import numpy as np
import torch

from rvr.live.causal_road import PlanarRig
from live_view import add_body
from rvr.core.short_window import Predictor
from rvr.experiments.v17_profile import measured,summary as gpu_summary


class Latest:
    def __init__(self):
        self.item=None
        self.last=-1
        self.dropped=0
        self.event=asyncio.Event()
        self.closed=False

    def put(self,index,item):
        if self.closed or index<=self.last:
            raise ValueError('Closed or stale input')
        self.dropped+=int(self.item is not None)
        self.last=index
        self.item=item
        self.event.set()

    def close(self):
        self.closed=True
        self.event.set()

    async def get(self):
        while self.item is None:
            if self.closed:return None
            await self.event.wait()
        item=self.item
        self.item=None
        self.event.clear()
        return item


def inputs(buf,rig):
    # Preserve the current timestamp even when it is off the original 4-frame grid.
    # Use exactly t, t-4, t-8, t-12 and clamp early history to the first observation.
    rows=list(buf)
    rows=[rows[0]]*(13-len(rows))+rows
    return dict(K=rig.K,target_K=rig.dest,
                **{k:np.stack([r[k] for r in rows]) for k in rows[0]})


def transport(rig,obs,old,distance,age,fill=False):
    """Use current evidence first. Only transport detail where ground and appearance agree."""
    live=obs['warp']
    if fill:
        from rvr.live.v18_detail import missing_surface
        fallback=missing_surface(live,obs['valid'])
    else:fallback=live
    if old is None or not 0<=age<=.55 or not 0<=distance<=10:
        return fallback,0.
    rgb,prev,valid=old
    # The rig moves along world Z. A point in front of the new rig was farther
    # from the previous rig by the forward distance. Never project the sky.
    camera=rig.target[:3,:3].T
    px=rig.dest@camera
    o=rig.target[:3,3]
    x,z=rig.X-o[0],rig.Z+distance-o[2]
    def plane(k):return px[k,0]*x-px[k,1]*o[1]+px[k,2]*z
    w=plane(2)
    u,v=(plane(i)/np.maximum(w,.01) for i in (0,1))
    def remap(im):return cv2.remap(im,u,v,cv2.INTER_LINEAR)
    support=(w>0)&(rig.Z>-3)&(rig.Z<65)&obs['valid']&(~obs['motion'])&(remap(valid.astype('f'))>.999)
    shift=remap(prev)
    diff=np.max(cv2.absdiff(live,shift),axis=2).astype('f')
    conf=support*np.maximum(0,1-cv2.blur(diff,(5,5))/38)
    alpha=np.minimum(conf,cv2.blur(conf,(5,5)))*.72*(1-age/.65)
    # A supported color correction is bounded to avoid painting a second vehicle.
    mapped=remap(rgb).astype('f')
    delta=np.clip(mapped-shift,-45,45)
    out=fallback+delta*alpha[:,:,None]
    if fill:
        # Do not pull previously observed foreground into a disoccluded hole.
        # Use only coarse generated background, tapering while a prediction ages.
        uncovered=(~obs['valid'])&(~obs['motion'])&(w>0)&(rig.Z>-3)&(rig.Z<60)
        missing=remap((~valid).astype('f'))
        mix=uncovered*missing*np.clip((.55-age)/.25,0,1)*.75
        out+=(cv2.GaussianBlur(mapped,(11,11),3.)-out)*mix[:,:,None]
        alpha=np.maximum(alpha,mix)
    out=np.clip(out,0,255).round().astype('uint8')
    return out,float(alpha.mean())


def percentiles(values):
    return dict(zip(('p50','p95','max'),np.percentile(np.asarray(values)*1000,[50,95,100]).tolist()))


async def stream(ws,session,reader,folder,policy,adapter):
    if policy not in ('latest','preview','filled','fused','hybrid','gated'):raise ValueError('Unknown schedule')
    direct=policy in ('latest','fused','hybrid','gated')
    predict=partial(measured,dual=policy in ('hybrid','gated'),gated=policy=='gated')
    rig=PlanarRig()
    first=rig.push(*reader.read(0))
    reader.close()
    mailbox=Latest()
    loop=asyncio.get_running_loop()
    trace,model,displayed,generated,raw=[],[],[],[],[]
    clock=(reader.seq-reader.seq[0])/36.
    state=None
    with ThreadPoolExecutor(1) as pool:
        def warmup():
            torch.cuda.set_device(0)
            cur,_=predict(Predictor(session,42),inputs([first],rig),3)
            add_body([cur],[rig.target])
            return Predictor(session,42)
        engine=await loop.run_in_executor(pool,warmup)
        rig=PlanarRig()
        torch.cuda.reset_peak_memory_stats()
        origin=now()
        (folder/'local_clock.txt').write_text(str(time()))

        async def show(im,i,src,blend):
            shown=add_body([im],[rig.target])[0]
            ok,jpg=cv2.imencode('.jpg',shown[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,91])
            if not ok:raise RuntimeError('JPEG failed')
            sent=now()
            await ws.send_bytes(jpg.tobytes())
            ack=await ws.receive(timeout=8)
            end=now()
            if ack.type!=WSMsgType.TEXT or ack.data not in ('raf','timer'):
                raise ConnectionError('Browser disconnected')
            trace.append(dict(i=i,source=src,blend=blend,ack=ack.data,browser=end-sent,
                              due=float(clock[i]),done=end-origin,total=end-origin-float(clock[i])))
            displayed.append(shown)

        async def consume():
            nonlocal state
            last_segment=0
            while (item:=await mailbox.get()) is not None:
                i,buf,distance,segment=item
                d=inputs(buf,rig)
                queued=now()
                if segment!=last_segment:
                    # No temporal VAE state crosses a gap in capture.
                    from rvr.core.tiny_wan import TinyVideo
                    engine.codec=TinyVideo(engine.session.tiny)
                    last_segment=segment
                rgb,stats=await loop.run_in_executor(pool,predict,engine,d,3)
                end=now()
                submit,sync=engine.session.net.host_ms
                model.append(dict(i=i,age=end-origin-clock[i],submit_ms=submit,sync_ms=sync,pre_ms=(queued-origin-clock[i])*1000,
                                  dispatch_ms=(end-queued)*1000-stats['wall'],**stats))
                generated.append(rgb)
                state=(i,distance,segment,(rgb,buf[-1]['warp'],buf[-1]['valid']))
                if direct:
                    if policy=='fused':
                        # Target-space observations are from the same request as the prediction.
                        from rvr.live.v18_detail import mix_visible
                        rgb=mix_visible(rgb,buf[-1]['warp'],buf[-1]['valid'])
                    await show(rgb,i,i,1.)

        async def ingest():
            buf=deque(maxlen=13)
            segment=0
            for i,due in enumerate(clock):
                await asyncio.sleep(max(0.,float(origin+due-now())))
                # Allow browser I/O and GPU job dispatch while decoding the four AVC streams.
                if i and due-clock[i-1]>.25:
                    segment+=1
                    buf.clear()
                obs=await asyncio.to_thread(lambda:rig.push(*reader.read(i)))
                buf.append(obs)
                raw.append(obs['warp'])
                if direct or i%4==0:
                    mailbox.put(i,(i,tuple(buf),rig.distance,segment))
                if not direct:
                    old,src,dist,age=None,None,rig.distance,0.
                    if state is not None and state[2]==segment:
                        j,dist,_,old=state
                        age=float(due-clock[j])
                    im,blend=transport(rig,obs,old,rig.distance-dist,age,fill=policy=='filled')
                    if blend>0:src=j
                    await show(im,i,src,blend)
            mailbox.close()

        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(ingest())
            tasks.create_task(consume())

    elapsed=now()-origin
    age=[r['total'] for r in trace]
    gaps=np.diff([r['done'] for r in trace])
    stats=dict(policy=policy,adapter=adapter,span=float(clock[-1]),elapsed=elapsed,
               samples=len(clock),generated=len(model),superseded=mailbox.dropped,
               shown=len(trace),generation_hz=len(model)/elapsed,display_hz=len(trace)/elapsed,
               first_ms=age[0]*1000,timers=sum(r['ack']=='timer' for r in trace),
               display_ms=percentiles(age),generated_ms=percentiles([r['age'] for r in model]),
               gap_ms=percentiles(gaps),browser_ms=percentiles([r['browser'] for r in trace]),
               capture_gap_ms=percentiles(np.diff(clock)),model_ms=gpu_summary(model),
               peak_mib=torch.cuda.max_memory_allocated()/2**20,
               assisted=sum(r['source'] is not None for r in trace) if not direct else 0)
    for key in ('pre_ms','dispatch_ms','submit_ms','sync_ms'):
        stats[key]=dict(zip(('p50','p95','max'),np.percentile([r[key] for r in model],[50,95,100]).tolist()))
    stats['denoise_over_1s']=sum(r['denoise']>1000 for r in model)
    for name,x in [('stats',stats),('trace',trace),('model',model)]:
        (folder/(name+'.json')).write_text(json.dumps(x,indent=2,allow_nan=False))
    for name,frames in [('current',displayed),('generated',generated),('projection',raw)]:
        np.save(folder/(name+'.npy'),np.stack(frames))
    print(stats,flush=True)
