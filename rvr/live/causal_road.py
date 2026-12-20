"""Small replay frontend for four local AVC TeslaCam recordings with BBBi SEI.

This uses an approximate static rig and a planar road. It doesn't run DA3,
segmentation or track objects. Don't use this reconstruction for driving.
"""
from pathlib import Path
import json
import struct
import subprocess
import cv2
import numpy as np

from rvr.geometry.road_view import pose, chase

CAMERAS=('front','back','left_repeater','right_repeater')


def varint(data, i):
    v=0
    for j in range(10):
        if i>=len(data):
            raise ValueError('Truncated SEI field')
        k=data[i]
        i+=1
        v|=(k&127)<<(7*j)
        if k<128:
            return v,i
    raise ValueError('Oversize SEI field')


def sequence_speed(path):
    """Read the local fixture's frame sequence numbers and speed. No GPS fields."""
    data=Path(path).read_bytes()
    pos=data.find(b'mdat')
    if pos<4:
        raise ValueError('Missing AVC payload')
    stop=pos-4+int.from_bytes(data[pos-4:pos],'big')
    if stop>len(data):
        raise ValueError('Truncated AVC payload')
    i=pos+4
    while i<stop-5:
        size=int.from_bytes(data[i:i+4],'big')
        i+=4
        if size<1 or i+size>stop:
            raise ValueError('Unexpected NAL unit')
        start=i
        i+=size
        if data[start]&31!=6 or data[start+3:start+7]!=b'BBBi':
            continue
        payload=data[start+7:i].replace(b'\0\0\3',b'\0\0')
        off=0
        seq=speed=None
        while off<len(payload)-1:
            key,off=varint(payload,off)
            kind=key&7
            if not key:
                break
            if kind==0:
                v,off=varint(payload,off)
                if key>>3==3:seq=v
            elif kind in (1,5):
                n=8 if kind==1 else 4
                if off+n>len(payload):break
                if key>>3==4:speed=struct.unpack_from('<d' if n==8 else '<f',payload,off)[0]
                off+=n
            else:
                break
            if seq is not None and speed is not None:
                break
        if seq is not None:
            if speed is None or not np.isfinite(speed) or not -5<=speed<90:
                raise ValueError('Need a valid speed field')
            yield start,seq,speed


def displayed_only(frames, packets):
    """Match SEI by byte offset. Never let extra SEI records shift later images."""
    if any(int(b['pts'])<=int(a['pts']) for a,b in zip(packets,packets[1:])):
        raise ValueError('Reordered frames are unsupported')
    result=[]
    i=0
    for index,p in enumerate(packets):
        start=int(p['pos'])
        stop=start+int(p['size'])
        first=i
        while i<len(frames) and frames[i][0]<stop:
            if frames[i][0]<start:
                raise ValueError('SEI outside AVC packet')
            i+=1
        if 'D' in p['flags'] and index<len(packets)-1:
            raise ValueError('Unexpected internal discard')
        if 'D' not in p['flags'] and i==first+1:
            result.append((index,*frames[first][1:]))
    if i!=len(frames):
        raise ValueError('Unindexed SEI data')
    return result


def causal_indices(common, count):
    """Use the latest available frame at each 10 Hz tick. Skip gaps without repeats."""
    common=np.array(sorted(common),dtype=np.int64)
    if len(common)<count or count<1:
        raise ValueError('Insufficient matched frames')
    ticks=common[0]+np.floor(np.arange((common[-1]-common[0])*10//36+1)*3.6).astype('int64')
    stream=common[np.searchsorted(common,ticks,side='right')-1]
    stream=stream[np.r_[True,np.diff(stream)>0]]
    if len(stream)<count:
        raise ValueError('Need another contiguous input file')
    return stream[-count:]


class Recording:
    def __init__(self, fronts, count):
        maps={k:{} for k in CAMERAS}
        self.speed={}
        self.discarded=0
        for front in fronts:
            if not front.name.endswith('-front.mp4'):
                raise ValueError('Select front MP4 paths')
            for cam,by_seq in maps.items():
                path=front.with_name(front.name[:-9]+cam+'.mp4')
                # The replay clock starts after indexing the synchronization metadata.
                frames=list(sequence_speed(path))
                packets=json.loads(subprocess.check_output([
                    'ffprobe','-v','error','-select_streams','v:0','-show_packets',
                    '-show_entries','packet=pts,flags,pos,size','-of','json',str(path)]))['packets']
                frames=displayed_only(frames, packets)
                self.discarded+=len(packets)-len(frames)
                if not frames or any(b[1]<=a[1] for a,b in zip(frames,frames[1:])):
                    raise ValueError('Non-monotone frame index')
                for j,seq,v in frames:
                    if seq in by_seq:
                        raise ValueError('Duplicate frame IDs across clips')
                    by_seq[seq]=(path,j)
                    if cam=='front':self.speed[seq]=v
        self.maps=maps
        self.seq=causal_indices(set.intersection(*(set(x) for x in maps.values())),count)
        self.open={}
        self.previous={}

    def read(self, i):
        seq=int(self.seq[i])
        images={}
        for cam in CAMERAS:
            path,j=self.maps[cam][seq]
            if cam not in self.open or path!=self.previous[cam][0]:
                if cam in self.open:self.open[cam].release()
                cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
                if not cap.isOpened():raise OSError('Unable to start AVC decoder')
                self.open[cam]=cap
                if j>0 and not cap.set(cv2.CAP_PROP_POS_FRAMES,j):
                    raise ValueError('AVC seeking failed')
                start=j
            else:
                cap=self.open[cam]
                start=self.previous[cam][1]+1
            if j<start:
                raise ValueError('Non-monotone camera index')
            for _ in range(start,j+1):
                if not cap.grab():raise ValueError('Incomplete camera stream')
            ok,x=cap.retrieve()
            if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES))!=j+1:
                raise ValueError('Decoder lost synchronization')
            self.previous[cam]=(path,j)
            images[cam]=cv2.resize(x,(640,480),interpolation=cv2.INTER_AREA)
        return seq,self.speed[seq],images

    def close(self):
        for cap in self.open.values():cap.release()
        self.open.clear()


class PlanarRig:
    """Use speed-integrated past front views only for missing nearby pavement."""
    def __init__(self, focal=706.):
        self.f=focal
        self.target=chase('express',0)
        self.source=pose(0,1.37,.7)
        self.K=np.array([[focal*.5,0,160],[0,focal*192/368,96],[0,0,1]],'f')
        self.dest=np.array([[251.2,0,160],[0,502.4*192/368,96],[0,0,1]],'f')
        y,x=np.indices((192,320),dtype='f')
        rays=np.stack((x,y,np.ones_like(x)),2)@np.linalg.inv(self.dest).T@self.target[:3,:3].T
        o=self.target[:3,3]
        scale=-o[1]/np.maximum(rays[:,:,1],.001)
        X=o[0]+scale*rays[:,:,0]
        Z=o[2]+scale*rays[:,:,2]
        self.X,self.Z=X,Z
        # Above the horizon use directions; below, intersect the ground up to 90 m.
        depth=np.minimum(scale,90.)
        den=np.maximum(.01,o[2]+depth*rays[:,:,2]-.7)
        u=320+focal*(o[0]+depth*rays[:,:,0])/den
        v=240+focal*(o[1]+depth*rays[:,:,1]+1.37)/den
        self.maps={'front':(u,v,(den>3)&(u>=4)&(u<635)&(v>2)&(v<418))}
        for side,cam in [(-1,'left_repeater'),(1,'right_repeater')]:
            a=X*side-.9
            b=1.35-Z
            u=320-side*306*(np.arctan2(a,b)-.91)
            v=246+308*np.arctan2(.8,np.hypot(a,b))
            ok=(a>.12)&(Z<1.75)&(Z>-9)&(abs(X)<5.5)&(u>30)&(u<610)&(v<440)
            self.maps[cam]=(u,v,ok)
        ang=np.arctan2(X,-2.3-Z)
        u=320-220*ang
        v=92+235*np.arctan2(.98,np.hypot(X,Z+2.3))+60*ang**2
        self.maps['back']=(u,v,(Z<-2.7)&(abs(X)<1.5)&(v<360)&(u>20)&(u<620))
        self.prev=None
        self.distance=0.
        self.past=[]

    def push(self, seq, speed, images):
        if self.prev:
            delta=seq-self.prev[0]
            if delta<=0:raise ValueError('Timestamp reversal')
            self.distance+=delta*(speed+self.prev[1])/72.
            if delta>9:self.past.clear()
        self.prev=seq,speed
        rgb=images['front']
        valid=np.zeros(self.Z.shape,bool)
        warp=np.zeros((*self.Z.shape,3),np.uint8)
        for cam,(u,v,ok) in self.maps.items():
            use=ok&~valid
            warp[use]=cv2.remap(images[cam],u,v,cv2.INTER_LINEAR)[use]
            valid|=use
        # Sample one past view per pavement pixel, near the centre of its lens.
        hole=~valid&(self.Z>-5)&(self.Z<16)&(abs(self.X)<5.2)
        y,x=np.where(hole)
        if len(x) and self.past:
            goal=np.maximum(7.,abs(self.X[y,x])*2.5)
            depths=self.Z[y,x][None]+np.array([self.distance-d-.7 for d,_ in self.past],'f')[:,None]
            ids=abs(depths-goal).argmin(0)
            for k,(_,frame) in enumerate(self.past):
                sel=ids==k
                z=depths[k,sel]
                yy,xx=y[sel],x[sel]
                u=320+self.f*self.X[yy,xx]/np.maximum(.1,z)
                v=240+self.f*1.37/np.maximum(.1,z)
                ok=(z>3)&(u>=10)&(u<629)&(v<414)&(v>270)
                warp[yy[ok],xx[ok]]=frame[v[ok].astype(int),u[ok].astype(int)]
                valid[yy[ok],xx[ok]]=True
        self.past=(self.past+[(self.distance,rgb)])[-18:]
        world=np.eye(4,dtype='f')
        world[2,3]=self.distance
        front=cv2.resize(rgb[56:424],(320,192),interpolation=cv2.INTER_AREA)
        return dict(rgb=front[:,:,::-1], warp=warp[:,:,::-1], valid=valid,
                    motion=np.zeros_like(valid), c2w=world@self.source, target_c2w=world@self.target)
