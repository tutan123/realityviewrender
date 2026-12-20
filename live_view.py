"""Loopback-only, browser-paced DriveRender inference from calibrated input scenes."""
from pathlib import Path
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import time
from functools import lru_cache

import cv2
import numpy as np
from aiohttp import web,WSMsgType

ROOT=Path(__file__).resolve().parent
SCENES={
    'route':('六路 · 公路长段','tmp/tesla/long/v3/public/da3_aligned_v4_rolling_both',10),
    'passing':('六路 · 旁车交接','tmp/tesla/long/v3/public/da3_aligned_v4_rolling_both_v5_locked_57_handoff_side_single_wide',10),
    'local':('本机四路 · 快速路','tmp/tesla/v3/express/da3_aligned_v4_rolling_v5_locked_57',10),
    'turn':('东京 · 台场转弯','tmp/cross/scenes/jp15367',10),
    'night':('东京 · 涩谷夜间','tmp/cross/scenes/jp2144',10),
    'day':('东京 · 品川直行','tmp/cross/scenes/jp1341',10),
    'sim':('仿真 · 六路路口','tmp/cross/scenes/sim018',12),
    'mini':('nuScenes · 城市街道','tmp/v9/six/valid/0103',10),
    'mini2':('nuScenes · 路边停车','tmp/v9/six/valid/0916',10),
}


def available():
    return {k:dict(name=name,hz=hz,ego=(ROOT/folder/'poses.npz').is_file())
            for k,(name,folder,hz) in SCENES.items() if (ROOT/folder/'scene.npz').is_file()}


@lru_cache(maxsize=2)
def source(key,width):
    from rvr.core.stream_render import resize_scene,windows
    folder=ROOT/SCENES[key][1]
    with np.load(folder/'scene.npz',allow_pickle=False) as raw:
        if width>raw['valid'].shape[2]:raise ValueError('Resolution exceeds scene size')
        data=resize_scene(dict(raw),(320,192) if width==320 else (640,368))
    n,h,w=data['valid'].shape
    poses=None
    if (folder/'poses.npz').is_file():
        with np.load(folder/'poses.npz') as p:poses=p['local']
        if len(poses)!=n:raise ValueError('Pose length mismatch')
    return data,poses,list(windows(n,5))


@lru_cache(maxsize=1)
def body_mesh():
    from rvr.live import ego_overlay
    return ego_overlay.make()


@lru_cache(maxsize=96)
def sprite(pose_key):
    from rvr.live.ego_overlay import draw,plane
    pose=np.array(pose_key).reshape(4,4)
    car=draw(body_mesh(),pose,scale=1)
    shade=plane(np.ones((368,640,3),np.float32),pose)[:,:,0]
    alpha=car[:,:,3]==255
    car[~alpha,3]=np.clip((1-shade[~alpha])*255,0,255).astype(np.uint8)
    return car


def add_body(rgb,poses):
    result=[]
    for frame,pose in zip(rgb,poses):
        car=sprite(tuple(pose.flatten()))
        if car.shape[:2]!=frame.shape[:2]:
            car=cv2.resize(car,(frame.shape[1],frame.shape[0]),interpolation=cv2.INTER_AREA)
        a=car[:,:,3:].astype('f')/255
        result.append((frame*(1-a)+car[:,:,:3]*a).round().astype(np.uint8))
    return np.stack(result)


def sheet(views):
    # Each row is a frame. Columns are the synchronized panels, not separate streams.
    n,h,w,c=views[0].shape
    rgb=np.concatenate(views,axis=2).reshape(n*h,-1,3)
    ok,compressed=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY,91])
    if not ok:raise RuntimeError('Frame encoding failed')
    return compressed.tobytes()


class Engine:
    """Only called from a single GPU thread. Reset history and both codec caches per run."""
    def __init__(self,weights,tiny):
        self.weights=weights
        self.tiny=tiny
        self.net=None
        self.owner=None
        self.refine=None

    def load(self):
        import torch
        from rvr.core.stream_render import Session
        cv2.setNumThreads(2)
        torch.set_num_threads(3)
        if self.net is None:
            self.net=Session(2,self.tiny,True,self.weights)
        return torch.cuda.get_device_name()

    def start(self,owner,key,width,seed,mode,car):
        import torch
        from rvr.core.tiny_wan import TinyVideo
        from rvr.core.model import DTYPE
        gpu=self.load()
        self.release(self.owner)
        d,poses,segments=source(key,width)
        n,h,w=d['valid'].shape
        self.d=d
        self.poses=poses if car else None
        self.segments=segments
        self.rng=torch.Generator(device='cuda').manual_seed(seed)
        self.hist=torch.randn((1,16,3,h//8,w//8),device='cuda',dtype=DTYPE,generator=self.rng)
        self.vae=TinyVideo(self.net.tiny)
        self.i=0
        self.mode=mode
        self.refine=None
        if mode!='v10':
            from rvr.live.refine_v11 import Refiner
            self.refine=Refiner()
        self.owner=owner
        torch.cuda.reset_peak_memory_stats()
        return dict(event='ready',gpu=gpu,frames=n,width=w,height=h,windows=len(segments),
                    seed=seed,mode=mode,car=self.poses is not None)

    def release(self,owner):
        if self.owner is owner:
            self.owner=None
            self.d=self.vae=self.hist=self.refine=self.poses=None

    def next(self,owner):
        import torch
        from rvr.core.model import DTYPE
        from rvr.core.geometry import pack_masks,window_rays
        if self.owner is not owner:raise ValueError('Session replaced')
        j,first,stop=self.segments[self.i]
        d=self.d
        ref=[first,stop-1]
        with torch.inference_mode():
            start=time.perf_counter()
            geo=self.vae.push(d['warp'][first:stop])
            off=first-1 if self.i else first
            packed=pack_masks(d['valid'][off:stop],d['motion'][off:stop])
            mask=torch.from_numpy(packed[:,:,-5:]).to('cuda',DTYPE)
            refs=self.vae.reference(d['rgb'][ref])
            rays=torch.from_numpy(window_rays(d,j,ref,False,5)).to('cuda',DTYPE)
            noise=torch.randn(geo.shape,dtype=DTYPE,device='cuda',generator=self.rng)
            z=self.net.net.sample(self.hist,noise,geo,mask,refs,self.net.text,rays,
                                  [1.,0.],'post',False,'thin')
            self.hist=z[:,:,-3:].contiguous()
            raw=self.vae.pull(z)
            core=time.perf_counter()-start
        if len(raw)!=stop-first:raise RuntimeError('Wrong number of frames')
        if self.refine is not None:
            corrected=self.refine.process(d,first,raw)
        generated=time.perf_counter()-start
        output=[raw] if self.mode=='v10' else ([corrected] if self.mode=='v11' else [raw,corrected])
        if self.poses is not None:output=[add_body(x,self.poses[first:stop]) for x in output]
        views=output+[d['rgb'][first:stop],d['warp'][first:stop]]
        payload=sheet(views)
        self.i+=1
        info=dict(event='batch',index=self.i,first=first,stop=stop,core_ms=round(core*1000,2),
                  gen_ms=round(generated*1000,2),server_ms=round((time.perf_counter()-start)*1000,2),
                  peak=round(torch.cuda.max_memory_allocated()/2**20),columns=len(views),
                  last=self.i==len(self.segments))
        if info['last']:self.release(owner)
        print('stream',self.mode,self.i,first,stop,info['gen_ms'],info['server_ms'],flush=True)
        return info,payload


def make_app(engine,port):
    pool=ThreadPoolExecutor(1,thread_name_prefix='renderer')
    hosts={f'127.0.0.1:{port}',f'localhost:{port}'}
    async def compute(fn,*args):
        return await asyncio.get_running_loop().run_in_executor(pool,fn,*args)

    @web.middleware
    async def local(request,handler):
        if request.host not in hosts or request.headers.get('Origin','http://'+request.host)!='http://'+request.host:
            raise web.HTTPForbidden()
        result=await handler(request)
        result.headers['Cache-Control']='no-store'
        result.headers['X-Frame-Options']='DENY'
        result.headers['Content-Security-Policy']="default-src 'self'; img-src 'self' blob: data:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self' ws://127.0.0.1:%d ws://localhost:%d; frame-ancestors 'none'"%(port,port)
        return result

    async def index(request):
        return web.Response(text=(ROOT/'assets/live.html').read_text('utf-8'),content_type='text/html')

    async def options(request):
        return web.json_response(dict(scenes=available(),v11=(ROOT/'rvr/live/refine_v11.py').is_file()))

    async def ws_handler(request):
        if not request.headers.get('Origin'):raise web.HTTPForbidden()
        ws=web.WebSocketResponse(max_msg_size=2048,heartbeat=20,receive_timeout=90)
        await ws.prepare(request)
        owner=object()
        begun=False
        try:
            async for msg in ws:
                if msg.type!=WSMsgType.TEXT:break
                x=json.loads(msg.data)
                if not begun:
                    k=x.get('scene')
                    mode=x.get('mode')
                    size=x.get('size')
                    seed=x.get('seed')
                    if (k not in available() or mode not in ('v10','v11','compare') or size not in (320,640)
                            or (size==640 and not available()[k]['ego'])
                            or type(seed)!=int or not 0<=seed<2**31 or type(x.get('car'))!=bool):
                        raise ValueError('Invalid settings')
                    begun=True
                    await ws.send_json(await compute(engine.start,owner,k,size,seed,mode,x['car']))
                elif x=={'next':True}:
                    info,payload=await compute(engine.next,owner)
                    await ws.send_json(info)
                    await ws.send_bytes(payload)
                    if info['last']:break
                else:break
        except (ConnectionError,asyncio.TimeoutError):pass
        except Exception as exc:
            if not ws.closed:
                await ws.send_json(dict(event='error',message='另一个窗口开始了推理' if str(exc)=='Session replaced' else '推理中断，请重试或选择较小分辨率'))
            import traceback
            traceback.print_exc()
        finally:
            await compute(engine.release,owner)
            await ws.close()
        return ws

    app=web.Application(middlewares=[local])
    app.router.add_get('/',index)
    app.router.add_get('/config',options)
    app.router.add_get('/live',ws_handler)
    async def startup(app):
        print('ready',await compute(engine.load),flush=True)
    async def cleanup(app):
        pool.shutdown(wait=True,cancel_futures=True)
    app.on_startup.append(startup)
    app.on_cleanup.append(cleanup)
    return app


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',type=int,default=8765)
    p.add_argument('--compact',type=Path,default=ROOT/'output/v10/DriveRender-v10.safetensors')
    p.add_argument('--tiny-root',type=Path,default=ROOT/'output/v10/runtime/taehv')
    args=p.parse_args()
    web.run_app(make_app(Engine(args.compact,args.tiny_root),args.port),host='127.0.0.1',port=args.port)
