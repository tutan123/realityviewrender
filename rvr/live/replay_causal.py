"""One-shot, loopback-only, paced test of local TeslaCam to browser canvas."""
import argparse
import asyncio
from collections import deque
import json
from pathlib import Path
import secrets
from time import perf_counter as now

from aiohttp import web, WSMsgType
import cv2
import numpy as np
import torch

from rvr.live.causal_road import PlanarRig, Recording
from live_view import add_body
from rvr.core.short_window import Predictor
from rvr.core.stream_render import Session
from rvr.core.student import attach


PAGE = """<!doctype html><meta charset="utf-8"><title>ADAPTER · Local replay</title>
<style>body{background:#10181e;color:#faf9ee;font:20px system-ui;margin:6vw auto;width:min(90vw,900px)}
canvas{width:100%}p{color:#94d9bd}</style><h2>ADAPTER　四路回放 · 仅显示当前帧</h2>
<canvas width="320" height="192"></canvas><p>准备中</p>
<script>
const ctx=document.querySelector("canvas").getContext("2d"), note=document.querySelector("p");
const socket=new WebSocket("ws://"+location.host+location.pathname+"/stream");
let n=0;
socket.onmessage=async e=>{
 const frame=await createImageBitmap(new Blob([e.data],{type:"image/jpeg"}));
 ctx.drawImage(frame,0,0);frame.close();note.textContent="已绘制 "+(++n)+" 张";
 const status=await Promise.race([new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r("raf")))),
   new Promise(r=>setTimeout(()=>r("timer"),120))]);
 socket.send(status);
};
socket.onclose=()=>{note.textContent+=" · 连接结束"};
</script>"""


def summary(xs):
    a=np.array(xs)*1000.
    return dict(zip(('p50','p95','max'), np.percentile(a,[50,95,100]).tolist()))


def packet(buf,rig):
    return dict(K=rig.K,target_K=rig.dest,
                **{k:np.stack([r[k] for r in buf]) for k in buf[0]})


def skip_update(index,count,age_seconds,max_age_ms):
    """Keep the first and last updates. Determine age using only this observation."""
    return (max_age_ms is not None and 0<index<count-1
            and age_seconds*1000>max_age_ms)


async def play(ws,session,reader,folder,max_age_ms=None):
    # Warmup only uses the first packet. Discard every streaming cache afterwards.
    rig=PlanarRig()
    first=reader.read(0)
    initial=packet([rig.push(*first)],rig)
    engine=Predictor(session,42)
    _,warm=engine.push(initial,0)
    add_body(warm,[rig.target])
    reader.close()
    del engine, initial, warm, first
    engine=Predictor(session,42)
    rig=PlanarRig()
    buf=deque(maxlen=13)
    current, groups, fronts, projections, responses=[],[],[],[],[]
    decode,geometry=[],[]
    clock=(reader.seq-reader.seq[0])/36.
    torch.cuda.reset_peak_memory_stats()
    origin=now()
    for i,due in enumerate(clock):
        await asyncio.sleep(max(0.,float(origin+due-now())))
        start=now()
        raw=reader.read(i)
        decoded=now()
        obs=rig.push(*raw)
        buf.append(obs)
        prepared=now()
        decode.append(decoded-start)
        geometry.append(prepared-decoded)
        if i%4:continue
        if skip_update(i,len(clock),prepared-origin-due,max_age_ms):
            # Continue ingesting every real observation for the planar rig and references.
            # Leave the streaming decoder at the last actual prediction.
            continue
        d=packet(buf,rig)
        _,frames=engine.push(d,(len(buf)-1)//4)
        generated=now()
        if len(frames)!=(4 if i else 1):raise RuntimeError('Unexpected output count')
        shown=add_body(frames[-1:],[rig.target])[0]
        ok,encoded=cv2.imencode('.jpg',shown[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,91])
        if not ok:raise RuntimeError('JPEG encoding failed')
        sent=now()
        await ws.send_bytes(encoded.tobytes())
        ack=await ws.receive(timeout=8)
        done=now()
        if ack.type!=WSMsgType.TEXT or ack.data not in ['raf','timer']:
            raise ConnectionError('Lost browser')
        responses.append(dict(index=i,due=float(due),queue=start-origin-due,model=generated-prepared,
                              compose=sent-generated,browser=done-sent,process=done-start,
                              total=done-origin-due,ack=ack.data))
        current.append(shown)
        groups.append(frames)
        fronts.append(obs['rgb'])
        projections.append(obs['warp'])
        if i%100==0:print('input',i,'age_ms',round((done-origin-due)*1000),flush=True)
    elapsed=done-origin
    durations={k:summary([r[k] for r in responses])
               for k in ('queue','model','compose','browser','process','total')}
    durations.update(decode=summary(decode),projection=summary(geometry))
    delivered=np.array([r['due']+r['total'] for r in responses])
    stats=dict(adapter=session.net.student_config['version'],samples=len(clock),
               span=float(clock[-1]),seconds=elapsed,hz=len(current)/elapsed,
               current=len(current),retroactive=3*(len(current)-1),discarded=reader.discarded,
               max_age_ms=max_age_ms,skipped_updates=(len(clock)+3)//4-len(current),
               longest_delivery_gap_ms=float(np.diff(delivered).max()*1000),
               gaps=int(sum(np.diff(reader.seq)>4)),largest_gap_ms=float(max(np.diff(clock))*1000),
               peak_mib=torch.cuda.max_memory_allocated()/2**20,
               timers=sum(r['ack']=='timer' for r in responses),durations_ms=durations,
               over_400ms=sum(bool(r['total']>.4) for r in responses),
               first_10s=summary([r['total'] for r in responses if r['due']<10]),
               last_10s=summary([r['total'] for r in responses if r['due']>=clock[-1]-10]))
    for key,data in [('stats',stats),('trace',responses)]:
        (folder/(key+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False))
    for key,frames in [('current',current),('projection',projections),('front',fronts)]:
        np.save(folder/key,np.stack(frames))
    np.save(folder/'retrospective',np.concatenate(groups))
    print(stats,flush=True)


async def main(a):
    if a.count<5 or a.count%4!=1:raise ValueError('Use 4k+1 synchronized inputs')
    if not a.out.resolve().is_relative_to(Path('output').resolve()):
        raise ValueError('Store private results in output/')
    a.out.mkdir(parents=True,exist_ok=False)
    reader=Recording(a.front,a.count)
    session=Session(2,a.tiny,True)
    cfg=attach(session,a.adapter)
    if cfg['version'] not in ('v14','v14-still','v16'):
        raise ValueError('Use a short-window adapter')
    policy=getattr(a,'policy','ordered')
    if policy!='ordered' and (cfg['version']=='v14' or a.max_age_ms is not None):
        raise ValueError('Latest-input mode requires independent geometry and no ordered deadline')
    app=web.Application()
    key='/'+secrets.token_urlsafe(18)
    complete=asyncio.get_running_loop().create_future()
    claimed=False

    async def page(req):
        title=cfg['version'].upper()
        if policy=='latest':title+=' · 最新观测'
        if policy=='fused':title+=' · 生成与当前投影融合'
        if policy=='gated':title+=' · V19'
        if policy=='hybrid':title+=' · 双解码与当前投影融合'
        if policy=='filled':title+=' · 几何预览与低频补洞'
        if policy=='preview':title+=' · 几何预览与低频生成'
        return web.Response(text=PAGE.replace('ADAPTER',title),
                            content_type='text/html',headers={'Cache-Control':'no-store'})

    async def run(req):
        nonlocal claimed
        if claimed or req.headers.get('Origin')!=origin or req.host!=origin[7:]:
            raise web.HTTPForbidden()
        ws=web.WebSocketResponse(max_msg_size=32)
        claimed=True
        try:
            await ws.prepare(req)
            if policy=='ordered':
                await play(ws,session,reader,a.out,a.max_age_ms)
            else:
                from rvr.live.v17_live import stream
                await stream(ws,session,reader,a.out,policy,a.adapter.name)
            await ws.close()
        except Exception as exc:
            if not complete.done():complete.set_exception(exc)
            raise
        if not complete.done():complete.set_result(None)
        return ws

    app.router.add_get(key,page)
    app.router.add_get(key+'/stream',run)
    runner=web.AppRunner(app,access_log=None,shutdown_timeout=3)
    await runner.setup()
    site=web.TCPSite(runner,'127.0.0.1',0)
    await site.start()
    origin='http://127.0.0.1:'+str(runner.addresses[0][1])
    (a.out/'url.txt').write_text(origin+key)
    print('Open the URL in',a.out/'url.txt',flush=True)
    try:
        await asyncio.wait_for(complete,timeout=300+2*a.count)
    finally:
        reader.close()
        await runner.cleanup()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--front',nargs='+',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path('output/v14/live'))
    parser.add_argument('--count',type=int,default=601)
    parser.add_argument('--policy',choices=['ordered','latest','preview','filled','fused','hybrid','gated'],default='ordered')
    parser.add_argument('--max-age-ms',type=int,help='Skip stale model inputs after projection, in milliseconds')
    parser.add_argument('--adapter',type=Path,default=Path('output/v14/still/short.safetensors'))
    parser.add_argument('--tiny',type=Path,default=Path('tmp/bench6/taehv'))
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    args=parser.parse_args()
    if args.max_age_ms is not None and args.max_age_ms<=0:parser.error('Use a positive age limit')
    asyncio.run(main(args))
