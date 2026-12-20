"""Recompute paired scores by region. Export aggregate numbers only."""
import json
from pathlib import Path

import cv2
import numpy as np

from rvr.data.cross_scenes import JP,WIDE,Index,japan_groups
from rvr.evaluation.edge_check import assess

ROOT=Path('tmp/base15')
OUT=Path('output/base15')
ARMS=['stream','seg','seg_history','stream_refs','seg_history_refs']
SITES=['15367','1341','2144']


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def prompt_change():
    folders=[Path('output/v15')/k/'jp15367' for k in ('geometry-empty-native','geometry')]
    a,b=[read(p/'follow.json') for p in folders]
    if a['prompt'] or not b['prompt'] or any(a[k]!=b[k] for k in
            ('seed','frames','resolution','projection','front_references','steps','checkpoint','sigmas')):
        raise ValueError('Not a matched prompt pair')
    x,y=[np.load(p/'follow.npy',mmap_mode='r') for p in folders]
    if x.shape!=y.shape or x.shape!=(37,480,832,3):raise ValueError('Inconsistent native run')
    delta=[float(np.abs(i.astype('int16')-j).mean()) for i,j in zip(x,y)]
    return dict(frame20=delta[19],mean=sum(delta)/len(delta))


def visible_regions():
    """Count valid rays on the chase view before diffusion. These include the car mesh."""
    regions={'tree':[0,0,208,160],'curb':[0,320,264,480],
             'fence':[500,0,832,112],'bumper':[345,375,475,467]}
    data={}
    for name in ['lidar','stream','seg','seg_history']:
        folder=Path('tmp/geo15') if name=='lidar' else ROOT/'scenes'/name
        with np.load(folder/'follow/jp15367/scene.npz') as f:
            valid=f['valid']
        if valid.shape!=(37,480,832):raise ValueError('Expected native coverage')
        data[name]={}
        for key,(x,y,r,b) in regions.items():
            roi=valid[:,y:b,x:r]
            data[name][key]=dict(frame20=float(roi[19].mean()),mean=float(roi.mean()))
    return dict(rectangles=regions,measurements=data)


def regions(db,site):
    groups=japan_groups(db,site,JP[site],37)
    tag='jp'+site+'-front'
    scene=Path('tmp/cross/scenes')/tag
    target=np.load(scene/'reference.npy')
    n,h,w,_=target.shape
    with np.load(scene/'scene.npz') as d:k=d['target_K']
    boxes=np.stack([db.motion(site,g[0]['timestamp'],db.sensor(g[0]),k,w,h) for g in groups])
    areas={'upper_left':np.s_[:,:h//3,:w//4],'lower_left':np.s_[:,2*h//3:,:w//4],
           'box':boxes}
    results={}
    for key in ['lidar',*ARMS]:
        folder=Path('output/v15/geometry-fixed') if key=='lidar' else OUT/'small'/key
        x=np.load(folder/('jp'+site)/'front.npy')
        if x.shape!=target.shape:raise ValueError(site)
        diff=np.abs(x.astype(np.int16)-target)
        results[key]={name:float(diff[area].mean()) if diff[area].size else None for name,area in areas.items()}
    return dict(pixels=int(boxes.sum()),metrics=results)


def collect():
    db=Index(Path('tmp/cross/japan'),'v2.X-train',(WIDE,))
    area={site:regions(db,site) for site in SITES}
    edge=assess(ARMS)
    laser=read(ROOT/'probe/metrics.json')
    records=[]
    for f in sorted((ROOT/'depth').glob('*/*/*.npz')):
        if f.parent.name[2:] not in SITES:continue
        with np.load(f) as d:records.append((float(d['seconds']),float(d['peak_mib'])))
    if len(records)!=222:raise ValueError('Expected six scenes and 222 camera rigs')
    masks=[]
    for site in SITES:
        for group in japan_groups(db,site,JP[site],37):
            for r in [*group[:6],group[-1]]:
                with np.load(ROOT/'masks'/(r['token']+'.npz')) as d:masks.append(float(d['seconds']))
    if len(masks)!=777:raise ValueError('Expected seven source cameras per exposure group')
    table={}
    for arm in ['lidar',*ARMS]:
        folder=Path('output/v15/geometry-fixed') if arm=='lidar' else OUT/'small'/arm
        cases={}
        for site in SITES:
            data={}
            for mode in ('front','follow'):
                m=read(folder/('jp'+site)/(mode+'.json'))
                if (m['seed']!=57000+int(site) or m['frames']!=37 or m['steps']!=2 or not m['prompt']
                        or m['front_references']!=arm.endswith('_refs') or m['resolution']!=[320,192]):
                    raise ValueError((site,arm,mode))
                data[mode]={k:m[k] for k in ('frames','seconds','seed','peak_mib','first','metrics') if k in m}
                data[mode]['projection']={k:v for k,v in m['projection'].items()
                        if k in ('current','filled','with_mesh','motion','first_frame_matches_projector','median_cpu_seconds_for_variants')}
            cases[site]=data
        avg={k:float(np.mean([s['front']['metrics'][k] for s in cases.values()]))
             for k in cases['15367']['front']['metrics']}
        for region in ('upper_left','lower_left'):
            avg[region]=float(np.mean([r['metrics'][arm][region] for r in area.values()]))
        box=[(r['metrics'][arm]['box'],r['pixels']) for r in area.values() if r['pixels']]
        avg['box']=float(sum(v*n for v,n in box)/sum(n for _,n in box))
        avg['fps']=222/sum(d[m]['seconds'] for d in cases.values() for m in ('front','follow'))
        table[arm]=dict(mean=avg,sites=cases)
    native={}
    for arm in ('stream','seg_history'):
        p=OUT/'native'/arm/'jp15367'/'follow.json'
        item=read(p)
        if (item['seed']!=72367 or item['resolution']!=[832,480] or item['steps']!=2
                or item['front_references'] or not item['native'] or item['frames']!=37
                or item['arm']!=arm or item['projection']['variant']!=arm):
            raise ValueError(f'Unexpected native protocol in {p}')
        native[arm]=item
    data=dict(checkout='5606c4dc33fd4ea7671cb765049fb8624f28efdc',
              protocol='3 sites x 37 front frames with excluded target, 3 x 37 follow without GT. 320x192, 2-step, fixed prompt. Model FPS excludes reconstruction and disk.',
              arms=table,boxes=area,edge=edge,depth=laser,native=native,prompt_change=prompt_change(),
              screen_motion=read(ROOT/'motion.json'),visible_regions=visible_regions(),
              pi3x=dict(groups=len(records),peak_mib=max(p for s,p in records),median_seconds=float(np.median([s for s,p in records]))),
              segmentation=dict(cameras=len(masks),median_seconds_per_image=float(np.median(masks))))
    Path('benchmarks/base15.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    for name,entry in table.items():print(name,entry['mean'])


if __name__=='__main__':
    cv2.setNumThreads(1)
    collect()
