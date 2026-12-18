"""Offline motion-compensated partial vehicle support for front-to-pillar handoffs.

Only previously matched, near-parallel cars with a well observed rear surface
qualify. All distances are approximate vehicle-frame metres on the road plane.
A cached surface is never a new observation. No playback through a blind gap.
"""
from dataclasses import dataclass
import cv2
import numpy as np


def robust_line(frames,values):
    dt=frames[:,None]-frames[None,:]
    da=values[:,None]-values[None,:]
    select=dt>=4
    if not select.any():
        return None
    velocity=np.median(da[select]/dt[select])
    at_end=np.median(values-velocity*(frames-frames[-1]))
    residual=np.median(abs(values-at_end-velocity*(frames-frames[-1])))
    return float(at_end),float(velocity),float(residual)


@dataclass
class Surface:
    link: dict
    anchor: int
    x: float
    z: float
    vx: float
    vz: float
    width: float
    image: np.ndarray
    depth: np.ndarray
    K: np.ndarray

    @staticmethod
    def visible(image,depth,instance,transform,K,zb,scatter):
        """Identify the owner of the winning depth, including when other cars overlap."""
        hit=np.zeros(zb.shape,bool)
        z=np.full_like(zb,1e6)
        if not instance.any():return hit
        scatter(image,np.where(instance,depth,0),instance,transform,K,
                np.empty((*zb.shape,3),'f'),z,hit,0)
        return hit&(z<=zb+.001)

    def translation(self,i,front_labels,side_labels,turn):
        """Require a live linked observation even when the cached shape is recent."""
        dt=i-self.anchor
        if not 1<=dt<=36 or abs(turn)>.05:
            return None
        front=front_labels==self.link['front']
        side=side_labels==self.link['pillar']
        in_side=i>=self.link['overlap'][0] and side.sum()>=450
        if front.sum()<450 and not in_side:
            return None
        if front.any() and not in_side:
            cols=np.flatnonzero(front.any(axis=0))
            if cols[0]>16 and cols[-1]<front.shape[1]-17:
                return None
        dx=self.vx*dt
        dz=self.vz*dt
        if in_side:
            # The outer edge of the pillar mask sees the far lateral corner.
            # Intersect that ray with the tracked far side, not the asphalt.
            sign=1 if self.link['camera']=='right_pillar' else -1
            cols=np.flatnonzero(side.any(axis=0))
            extreme=cols[-1] if sign>0 else cols[0]
            ray=sign*(extreme-320)/342
            yaw=1.23
            lateral=np.sin(yaw)+ray*np.cos(yaw)
            forward=np.cos(yaw)-ray*np.sin(yaw)
            if lateral<.3:return None
            observed=(sign*(self.x+dx)+self.width/2-.91)*forward/lateral
            # Front camera is .70 m ahead of the vehicle origin.
            delta=observed-(self.z+dz+.7)
            if abs(delta)>4.:return None
            dz+=min(1.,max(0.,(i-self.link['overlap'][0]+1)/5))*delta
        if self.z+dz+.7<.15:return None
        return dx,dz

    def pillar_depth(self,delta,labels,depth):
        """Intersect side rays with the rear and near side of the same upright box."""
        region=(labels==self.link['pillar'])&(depth>0)
        if not region.any():return
        sign=1 if self.link['camera']=='right_pillar' else -1
        dx,dz=delta
        x=sign*(self.x+dx)-.91
        rear=self.z+dz+.7
        y,u=np.nonzero(region)
        r=sign*(u-320)/342
        a=np.sin(1.23)+r*np.cos(1.23)
        b=np.cos(1.23)-r*np.sin(1.23)
        d=np.maximum((x-self.width/2)/np.maximum(a,.01),rear/np.maximum(b,.01))
        # Reject inconsistent observations rather than stretching them onto the road.
        hit=(a*d<x+self.width/2+.15)&(b*d<rear+5.0)&(d>0)&(d*(y-194)/342<1.4)
        depth[region]=np.where(hit,d,0)


def estimate_surface(link,instances,video,depth,K):
    end=link['overlap'][0]
    samples=[]
    for i in range(max(0,end-52),end):
        m=instances[i]==link['front']
        y,x=np.nonzero(m)
        if len(x)<800 or x.min()<10 or x.max()>m.shape[1]-11 or y.max()>m.shape[0]-9:
            continue
        z=float(np.median(depth[i][m]))
        bottom=float(np.percentile(y,99.6))-K[1,2]
        contact=K[1,1]*1.37/max(bottom,1)
        width=(int(x.max())-int(x.min()))*z/K[0,0]
        height=(int(y.max())-int(y.min()))*z/K[1,1]
        if not (4<z<32 and .8<z/contact<1.2 and 1.2<width<3.1 and .85<height<2.8):
            continue
        samples.append((i,(np.median(x)-K[0,2])*z/K[0,0],z,width))
    if len(samples)<8:return None
    samples=np.array(samples[-16:])
    t,x,z,w=samples.T
    if t[-1]-t[0]>23 or end-t[-1]>30 or t[-1]-t[0]<7:return None
    x0,vx,ex=robust_line(t,x)
    z0,vz,ez=robust_line(t,z)
    sign=1 if link['camera']=='right_pillar' else -1
    # Reject lane changes, stopped relative motion and noisy depth.
    if (abs(vx)>.04 or not -.65<vz<-.035 or ex>.2 or ez>.42
            or not 1.6<sign*x0<6. or abs(z0-z[-1])>.45):
        return None
    a=int(t[-1])
    m=instances[a]==link['front']
    y,x=np.nonzero(m)
    top,left=int(y.min()),int(x.min())
    roi=np.s_[top:y.max()+1,left:x.max()+1]
    crop=K.copy()
    crop[:2,2]-=[left,top]
    zmap=np.where(m[roi],depth[a][roi].clip(.92*z0,1.08*z0),0).astype('f')
    # Smooth depth only inside this object. Discontinuities in an estimated
    # rear surface otherwise separate the two sides as it approaches.
    sigma=max(1.,zmap.shape[1]*.04)
    weight=cv2.GaussianBlur(m[roi].astype('f'),(0,0),sigma)
    blurred=cv2.GaussianBlur(zmap,(0,0),sigma)
    zmap[m[roi]]=(blurred/weight.clip(.001))[m[roi]]
    return Surface(link,a,x0,z0,vx,vz,float(np.median(w)),video[a][roi].copy(),zmap,crop)


def fill_surface(surface,delta,front_to_target,im,valid,motion,observed_z,scatter,close,same,reused,
                 single_surface=False):
    if delta is None:return 0
    shift=np.eye(4,dtype='f')
    shift[0,3],shift[2,3]=delta
    tex=np.zeros_like(im)
    hit=np.zeros_like(motion)
    z=np.full_like(observed_z,1e6)
    depth=surface.depth
    if single_surface:
        # Reduce parallax within the observed rear face. A noisy disparity
        # jump tends to split the body into two as it approaches the lens.
        depth=np.where(depth>0,surface.z+.25*(depth-surface.z),0).astype('f')
    scatter(surface.image,depth,depth>0,front_to_target@shift,
            surface.K,tex,z,hit,0)
    if not hit.any():return 0
    near=cv2.erode(z,np.ones((5,5),'uint8'))
    close(tex,hit,5)
    # Select a single rear texture where the linked fragments overlap. Protect
    # other vehicles and any nearer measured foreground.
    observed=same&cv2.dilate(hit.astype('uint8'),np.ones((13,13),'uint8')).astype(bool)
    if observed.sum()<20:return 0
    use=hit&((~motion&(observed_z>near+.15))|same)&~reused
    # A second partial bumper just beyond the outline often becomes a second
    # car. Mark only a narrow, mostly overlapping same-ID fringe as unknown.
    # Leave large disjoint observations and unrelated tracks untouched.
    fringe=same&~hit&~reused
    if single_surface and fringe.any():
        # A fragment can contain a few outliers far from its main cluster.
        # Decide by distance per pixel and only on verified same-ID pixels.
        width=np.count_nonzero(hit.any(axis=0))
        distance=cv2.distanceTransform((~hit).astype('uint8'),cv2.DIST_L2,5)
        overlap=(same&hit).sum()
        if overlap>.45*same.sum() and fringe.sum()<.45*hit.sum():
            drop=fringe&(distance<.32*width)
            valid[drop]=False
            motion[drop]=False
            im[drop]=0
    elif fringe.any() and (same&hit).sum()>.60*same.sum() and fringe.sum()<.28*hit.sum():
        width=np.count_nonzero(hit.any(axis=0))
        distance=cv2.distanceTransform((~hit).astype('uint8'),cv2.DIST_L2,5)
        if distance[fringe].max()<.22*width:
            valid[fringe]=False
            motion[fringe]=False
            im[fringe]=0
    reused|=use
    im[use]=tex[use]
    motion[use]=True
    valid[use]=True
    return int(use.sum())
