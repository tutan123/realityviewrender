"""Sample a synchronized clip from local Tesla FSD Drive video/metadata exports."""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

CAMERAS=('front','back','left_repeater','right_repeater','left_pillar','right_pillar')

def indices(index_maps,start,count):
    if count<17 or count%20!=17:
        raise ValueError('Use 17 + 20k output frames')
    common=np.array(sorted(set.intersection(*(set(m) for m in index_maps.values()))))
    if not common.size:raise ValueError('No shared frames')
    target=round(start*36)+np.rint(np.arange(-18,count)*3.6).astype(int)
    seq=common[np.abs(common[:,None]-target).argmin(0)]
    if np.any(np.diff(seq)<=0) or abs(seq-target).max()>2:
        raise ValueError('Not enough synchronized frames within this clip (includes 18 pre-roll frames)')
    return seq

def load(root,output,clip,start,count):
    with (root/'sync.csv').open() as f:
        rows=[x for x in csv.DictReader(f) if x['clip_id']==clip]
    maps={name:{int(r['frame_seq_no']):int(r['frame_index']) for r in rows if r['camera']==name} for name in CAMERAS}
    seq=indices(maps,start,count)
    with (root/'speed.csv').open() as f:
        data=np.array([(int(r['frame_seq_no']),float(r['vehicle_speed_mps']),float(r['heading_change_deg']))
                       for r in csv.DictReader(f) if r['clip_id']==clip])
    data=data[np.argsort(data[:,0])]
    if data[0,0]>seq[0] or data[-1,0]<seq[-1]:raise ValueError('Telemetry coverage')
    speed=np.interp(seq,data[:,0],data[:,1])
    yaw=np.interp(seq,data[:,0],np.unwrap(np.deg2rad(data[:,2])))
    travel=np.cumsum(np.r_[0,np.diff(seq)*(speed[:-1]+speed[1:])/72])
    output.mkdir(exist_ok=False,parents=True)
    np.save(output/'travel2.npy',travel)
    np.save(output/'yaw.npy',gaussian_filter1d(yaw-yaw[18],2))
    np.save(output/'sequence.npy',seq)
    for name in CAMERAS:
        ids=[maps[name][int(s)] for s in seq]
        video=cv2.VideoCapture(str(root/clip/(name+'.mp4')))
        video.set(cv2.CAP_PROP_POS_FRAMES,ids[0])
        frames=np.lib.format.open_memmap(output/(name+'.npy'),'w+',np.uint8,(len(seq),480,640,3))
        j=0
        try:
            for ix in range(ids[0],ids[-1]+1):
                if not video.grab():raise RuntimeError((name,ix))
                if ix!=ids[j]:continue
                ok,im=video.retrieve()
                if not ok:raise RuntimeError((name,ix))
                frames[j]=cv2.resize(im,(742,480),interpolation=cv2.INTER_AREA)[:,51:691]
                j+=1
        finally:
            video.release()
        if j!=len(seq):raise RuntimeError('Incomplete sync')
        frames.flush()
        print(name,len(seq),round(travel[-1]-travel[18],2),'m')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--clip',default='clip_02')
    p.add_argument('--start',type=float,default=139)
    p.add_argument('--frames',type=int,default=317)
    a=p.parse_args()
    load(a.root,a.dest,a.clip,a.start,a.frames)
