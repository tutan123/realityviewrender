"""Publish aggregate measurements, and optionally create local (private) comparisons."""
import argparse
from datetime import datetime
import csv
import json
from pathlib import Path
import numpy as np

V=Path('output/v17')
Q=Path('output/v18')
B=Path('benchmarks')


def read(path):return json.loads(path.read_text())


def telemetry(key,model,trace):
    # Optional nvidia-smi csv from the host. Do not publish wall-clock samples.
    path=Path('tmp/v17')/(key+'-gpu.csv')
    if not path.is_file():return None
    start=float((V/key/'local_clock.txt').read_text())
    clock={row['i']:row['due'] for row in trace}
    with path.open() as f:
        gpu=np.array([[datetime.strptime(x[0],'%Y/%m/%d %H:%M:%S.%f').timestamp()-start,
                       *map(float,x[1:6])] for x in list(csv.reader(f))[1:]])
    data={}
    for mode in ['normal','slow']:
        rows=[]
        n=0
        for r in model:
            if (r['wall']>500)!=(mode=='slow'):continue
            end=clock[r['i']]+r['age']
            rows.extend(gpu[(gpu[:,0]>=end-r['wall']/1000)&(gpu[:,0]<=end)])
            n+=1
        if rows:
            data[mode]=dict(calls=n,readings=len(rows),median=dict(zip(
                ['clock_mhz','utilization_pct','memory_mib','temperature_c','power_w'],
                np.median(rows,axis=0)[1:].tolist())))
    return data


def verify(name):
    root=V/name
    stats=read(root/'stats.json')
    model,trace=[read(root/(f+'.json')) for f in ('model','trace')]
    assert stats['timers']==0 and stats['shown']==len(trace) and stats['generated']==len(model)
    assert all(b['done']>a['done'] and b['i']>a['i'] for a,b in zip(trace,trace[1:]))
    assert all(r['source'] is None or r['source']<=r['i'] for r in trace)
    direct=stats['policy'] in ('latest','hybrid','fused')
    assert len(model)+stats['superseded']==(stats['samples'] if direct else (stats['samples']+3)//4)
    if direct:assert [r['i'] for r in model]==[r['i'] for r in trace]
    stats['gpu']=telemetry(name,model,trace)
    stats['over_500_ms']=sum(r['wall']>500 for r in model)
    stats['distinct_assists']=len({r['source'] for r in trace if r['source'] is not None}) if not direct else 0
    return stats


def collect():
    rows={k:verify(k) for k in ('latest','preview','hybrid','filled')}
    ref=np.load(V/'latest/projection.npy',mmap_mode='r')
    for k in rows:
        assert np.array_equal(ref,np.load(V/k/'projection.npy',mmap_mode='r'))
    assert np.array_equal(ref[::4],np.load('output/v16/paced/projection.npy',mmap_mode='r'))
    (B/'v17.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    for k,r in rows.items():print(k,r['gpu'],r['distinct_assists'])


def comparisons(japan):
    from rvr.media.v16_report import label,grid,LABELS
    from rvr.experiments.paired_v16 import load
    for key in LABELS:
        if key.startswith('jp')!=japan:continue
        ref,_,endpoint,_=load(key)
        views=[('Real front' if japan else 'V15 / offline teacher',ref),('V16 / endpoint',endpoint),
               ('V18 / dual decode',np.load(Q/key/'dual.npy')),('V18 / hybrid',np.load(Q/key/'hybrid.npy'))]
        for i,frame in enumerate(grid(views)):
            yield label(frame,f'{key}   |   frame {i*4+1}')


def paced():
    """Render at the observed acknowledgement times, including waits and late deliveries."""
    from rvr.media.japan_media import label
    items=[]
    for name,title in [('latest','V17 / latest'),('hybrid','V18 / hybrid'),
                       ('preview','V17 / projection'),('filled','V18 / fill preview')]:
        frames=np.load(V/name/'current.npy',mmap_mode='r')
        trace=read(V/name/'trace.json')
        assert len(trace)==len(frames)
        items.append((title,frames,np.array([r['done'] for r in trace]),trace))
    stop=max(t[-1] for _,_,t,_ in items)
    for i in range(int(np.ceil(stop*10))+1):
        now=i/10
        views=[]
        for title,frames,ack,trace in items:
            j=np.searchsorted(ack,now,side='right')-1
            x=frames[j] if j>=0 else np.zeros_like(frames[0])
            info=' ---' if j<0 else f"   #{trace[j]['i']+1}"
            views.append(label(x,title+info))
        grid=np.vstack([np.hstack(views[:2]),np.hstack(views[2:])])
        yield label(grid,f'{now:05.1f} s   |   camera sample #')


def media():
    from rvr.media.japan_media import movie
    import cv2
    for name,frames,fps in [('japan',comparisons(True),2.5),('mini',comparisons(False),2.5),('replay',paced(),10)]:
        movie(Q/(name+'.mp4'),frames,fps)
    for key,idx in [('mini0916',15),('jp3525-front',4)]:
        from rvr.experiments.paired_v16 import load
        y,_,a,_=load(key)
        b=np.load(Q/key/'hybrid.npy')
        sheet=np.hstack([y[idx],a[idx],b[idx]])
        if not cv2.imwrite(str(Q/(key+'.png')),sheet[:,:,::-1]):raise OSError(key)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--private',action='store_true')
    args=p.parse_args()
    collect()
    if args.private:media()
