"""Sparse front-to-pillar associations and local rear pavement blending."""
import numpy as np
import cv2

def border_tracks(images,labels,right):
    """Summarize only sizeable, near-field observations touching the requested edge."""
    result={}
    for i,seg in enumerate(labels):
        band=seg[:,-24:] if right else seg[:,:24]
        for key in np.unique(band):
            if not key:continue
            y,x=np.nonzero(seg==key)
            if len(x)<450 or y.max()-y.min()<36 or y.max()<280:continue
            c=np.median(images[i,y[::9],x[::9]],axis=0)
            # Remove exposure from the matching descriptor.
            result.setdefault(int(key),{})[i]=(len(x),c-c.mean(),int(y.max()-y.min()))
    return result

def match_edges(a,b):
    """Conservative one-to-one links. A track must leave the front as the side view grows."""
    proposals=[]
    for j,src in a.items():
        for k,dst in b.items():
            common=sorted(src.keys()&dst.keys())
            if len(common)<2:continue
            first,last=common[0],common[-1]
            if last-first>10 or max(src)>last+2 or min(dst)<first-2:continue
            if src[last][0]>.9*src[first][0] or dst[last][0]<1.10*dst[first][0]:continue
            color=float(np.median([np.linalg.norm(src[t][1]-dst[t][1]) for t in common]))
            ratio=float(np.median([src[t][2]/dst[t][2] for t in common]))
            if not .45<ratio<2.1 or color>15:continue
            proposals.append((color+4*abs(np.log(ratio)),j,k,common))
    used=set()
    links=[]
    for score,j,k,overlap in sorted(proposals):
        if ('a',j) in used or ('b',k) in used:continue
        used.update([('a',j),('b',k)])
        links.append(dict(front=j,pillar=k,overlap=overlap,score=round(float(score),3)))
    return links

def associate(frames,labels):
    """Find linked fragments during simultaneous border observations.

    This is an offline assignment using the short overlap. It never fills a missing
    vehicle from an earlier frame or assumes an association across a blind gap.
    """
    links=[]
    for cam in ('left_pillar','right_pillar'):
        if cam not in frames:continue
        right=cam.startswith('right')
        a=border_tracks(frames['front'],labels['front'],right)
        b=border_tracks(frames[cam],labels[cam],not right)
        for link in match_edges(a,b):
            j,k=link['front'],link['pillar']
            overlap=link['overlap']
            # One-way changeover avoids flicker when the visible areas are close.
            switch=next((i for i in overlap if b[k][i][0]>=a[j][i][0]),overlap[-1]+1)
            links.append(dict(camera=cam,switch=switch,**link))
    return links

def contact_depth(z,labels,links,camera,i):
    """Limit depth spread on linked side vehicles and adjust toward wheel-road contact.

    Two cameras can see disjoint parts of the same vehicle. Retain both sets
    of points, allowing the front view to win on actual pixel collisions.
    """
    for link in links:
        if camera!=link['camera'] or i<link['overlap'][0]:continue
        region=(labels==link['pillar'])&(z>0)&np.isfinite(z)
        if region.sum()<450:continue
        bottom=np.percentile(np.where(region)[0],99)
        if not 260<bottom<431:continue
        values=z[region]
        median=np.median(values)
        road=342*1.28/(bottom-194)
        if not .65*median<road<1.6*median:continue
        # A wheel can be partly hidden. Keep the contact estimate a soft prior.
        gain=np.clip(.5+.5*road/median,.82,1.20)
        z[region]=np.clip(values,.88*median,1.12*median)*gain
    return z

def excluded(links,frame,camera):
    for link in links:
        if frame not in link['overlap']:continue
        if camera=='front' and frame>=link['switch']:yield link['front']
        if camera==link['camera'] and frame<link['switch']:yield link['pillar']

class RearBlend:
    """Exposure matching on observed stationary asphalt, followed by a soft overlap."""
    def __init__(self):
        self.offset=None
        self.errors=[]

    def apply(self,dst,src,valid,usable,X,Z):
        support=valid&usable
        if not usable.any():return 0
        if support.sum()>=120:
            delta=dst[support]-src[support].astype('f')
            bias=np.median(delta,axis=0).clip(-65,65)
            self.offset=bias if self.offset is None else .65*self.offset+.35*bias
            self.errors.append((float(np.median(abs(delta))),float(np.median(abs(delta-self.offset)))))
        bias=self.offset if self.offset is not None else np.zeros(3,'f')
        # The crop bounds below are in local vehicle coordinates.
        alpha=np.clip((1.43-np.abs(X[usable]))/.54,0,1)*np.clip((-Z[usable]-2.7)/.93,0,1)
        alpha=np.where(valid[usable],.6*alpha**2*(3-2*alpha),1.).astype('f')
        dst[usable]+=alpha[:,None]*((src[usable]+bias).clip(0,255)-dst[usable])
        valid[usable]=True
        return int((alpha>.01).sum())
