"""Opt-in V12 conditioning for the 640x368 Tesla projection grid.

Static observations, unknown pixels, and moving instances stay distinct.
Metric depth is emitted only where the last operation has known geometry.
"""
from collections import defaultdict

import cv2
import numpy as np

OPTIONS=('filter','gaps','gains','guard','ego','proxy')


def supported(z,moving):
    """Discard isolated static returns. Keep thin surfaces with opposing support."""
    valid=np.isfinite(z)&(z>0)
    r=np.where(valid,z,0)
    p=np.pad(r,1)
    h,w=z.shape
    tol=np.maximum(.08,r*.045)
    votes=np.zeros_like(r,dtype=np.uint8)
    line=np.zeros_like(valid)
    for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
        a=p[1+dy:1+dy+h,1+dx:1+dx+w]
        b=p[1-dy:1-dy+h,1-dx:1-dx+w]
        plus=(a>0)&(abs(a-r)<tol)
        minus=(b>0)&(abs(b-r)<tol)
        votes+=plus
        votes+=minus
        line|=plus&minus
    return valid&(moving|line|(votes>=4))


def gaps(valid):
    """Test once before history contributes, so a hole can shrink as it fills."""
    opened=cv2.morphologyEx((~valid).astype('uint8'),cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    _,labels,stats,_=cv2.connectedComponentsWithStats(opened,8)
    return (~valid)&(labels>0)&(stats[labels,cv2.CC_STAT_AREA]>=64)


def observed_depth(zb):
    # Legacy road_view adds 400 per history frame. 375 is interpolated colour.
    known=np.isfinite(zb)&(zb>0)&(zb<1e4)
    z=np.where(known,zb,0)%400
    return np.where(z<=350,z,0).astype('f')


def visibility(alpha,vehicle_z,scene_z,motion,epsilon=.10):
    """Respect nearer surfaces and conservatively protect unknown moving depths."""
    measured=np.isfinite(scene_z)&(scene_z>0)
    return (alpha>0)&np.where(measured,vehicle_z<=scene_z+epsilon,~motion)


class Geometry:
    def __init__(self,options):
        self.options=frozenset(options)
        if self.options-set(OPTIONS):
            raise ValueError('Unknown geometry option')
        self.values=defaultdict(list)
        self.gain={}
        self.boxes={}
        self.mesh=None
        self.depth=[]
        self.ego=[]
        self.guard=[]
        self.proxy=[]
        self.candidates=[]

    def balance(self,camera,scene,sample,overlap):
        """Estimate a bounded per-camera gain from current overlapping asphalt."""
        if 'gains' not in self.options or camera=='back':
            return sample
        src=sample[overlap].astype('f')
        dst=scene[overlap]
        good=(src.min(1)>18)&(dst.min(1)>18)&(src.max(1)<230)&(dst.max(1)<230)
        good&=(np.ptp(src,axis=1)<45)&(np.ptp(dst,axis=1)<45)
        if good.sum()<192:return sample
        a,b=src[good],dst[good]
        estimate=np.clip(np.median(b/a,axis=0),.82,1.22)
        estimate=.7*self.gain.get(camera,estimate)+.3*estimate
        before=np.abs(a-b).mean()
        after=np.abs(a*estimate-b).mean()
        if after>=before:return sample
        self.gain[camera]=estimate
        self.values[camera+'_overlap_error'].append([float(before),float(after)])
        return np.rint(sample*estimate).clip(0,255).astype('uint8')

    def protect(self,i,instances,z,K,T,dst,depth,valid,motion):
        """Mark disputed background as unknown near a cropped vehicle.

        The width prior is used ONLY as a veto. Never synthesize observations,
        erase known foreground or overwrite another vehicle's silhouette.
        """
        h,w=instances.shape
        self.candidates=[]
        disputed=np.zeros_like(valid)
        # Instance segmentation can leave a few unlabelled pixels along the crop.
        margin=max(2,round(.01*w))
        edge=np.union1d(instances[:,:margin].ravel(),instances[:,-margin:].ravel())
        for key in edge:
            if not key:continue
            y,x=np.where(instances==key)
            if len(x)<.012*h*w or np.ptp(y)<h*.18 or np.ptp(x)>w*.45:continue
            sign=-1 if x.min()<margin else 1
            d=z[y,x]
            ok=np.isfinite(d)&(d>2)&(d<16)
            if ok.mean()<.8:continue
            d=d[ok]
            lateral=sign*(x[ok]-K[0,2])*d/K[0,0]
            vertical=(y[ok]-K[1,2])*d/K[1,1]
            if not (.75<np.ptp(vertical)<3.2):continue
            near=np.percentile(lateral,15)
            rear=np.percentile(d,8)
            if not (1.45<near<6 and 3<rear<13):continue
            old=self.boxes.get((key,sign))
            streak=1
            if old and old[0]==i-1 and abs(rear-old[2])<1.2:
                streak=old[3]+1
                near=.7*old[1]+.3*near
                rear=.55*old[2]+.45*rear
            self.boxes[key,sign]=(i,near,rear,streak)
            if streak<3:continue
            # Veto only the area adjacent to the directly observed fragment.
            corners=np.array(np.meshgrid(sign*np.array([near,near+1.75]),
                             [-.025,1.33],[rear-.25,rear+2.5])).reshape(3,-1).T
            pts=corners@T[:3,:3].T+T[:3,3]
            if pts[:,2].min()<2:continue
            q=pts@dst.T
            pixels=np.rint(q[:,:2]/q[:,2:]).astype('i')
            mask=np.zeros(valid.shape,'uint8')
            cv2.fillConvexPoly(mask,cv2.convexHull(pixels),1)
            if (motion&(mask>0)).sum()<50:continue
            # Require real moving support within one projected car width.
            radius=int(np.clip(dst[0,0]*1.7/pts[:,2].mean(),4,62))
            close=cv2.distanceTransform((~motion).astype('uint8'),cv2.DIST_L2,3)<radius
            disputed|=(mask>0)&close&valid&~motion&((depth==0)|(depth>pts[:,2].min()+.5))
            self.candidates.append((sign,near,rear,mask>0,close))
        return disputed

    def proxy_layer(self,im,valid,motion,depth,T):
        """Exploratory passenger-car prior. Mark synthetic pixels separately."""
        from rvr.live.ego_overlay import draw,make
        if self.mesh is None:self.mesh=make()
        synthetic=np.zeros_like(valid)
        for side,near,rear,area,close in self.candidates:
            measured=motion&area&~synthetic
            if measured.sum()<50:continue
            color=np.percentile(im[measured],75,axis=0)[::-1]*1.1
            actor=np.linalg.inv(T).copy()
            actor[:3,3]-=[side*(near+.88),1.37,rear+2.05]
            rgba,z=draw(self.mesh,actor,scale=1,with_depth=True,body_color=color)
            hit=(rgba[:,:,3]>0)&close
            if hit.sum()<100 or (hit&measured).sum()<.08*measured.sum():continue
            use=hit&~motion&((depth==0)|(z<depth))
            im[use]=rgba[use,:3][:,::-1]
            depth[use]=z[use]
            valid[use]=True
            motion[use]=True
            synthetic|=use
        return synthetic

    def finish(self,i,im,valid,motion,depth,pose,labels,z,K,transform,dst):
        """Work on the projection's BGR float buffer, before VAE encoding."""
        disputed=np.zeros_like(valid)
        synthetic=np.zeros_like(valid)
        if self.options.intersection(('guard','proxy')):
            disputed=self.protect(i,labels,z,K,transform,dst,depth,valid,motion)
            valid[disputed]=False
            im[disputed]=0
            depth[disputed]=0
            if 'proxy' in self.options:
                synthetic=self.proxy_layer(im,valid,motion,depth,transform)
                disputed&=~synthetic
        visible=np.zeros_like(valid)
        if 'ego' in self.options:
            from rvr.live.ego_overlay import make,draw,plane
            if self.mesh is None:self.mesh=make()
            rgba,car_z=draw(self.mesh,pose,scale=1,with_depth=True)
            visible=visibility(rgba[:,:,3],car_z,depth,motion)
            shade=plane(np.ones_like(im),pose)[:,:,0]
            near=car_z[visible].min() if visible.any() else np.inf
            shadow=valid&~motion&~visible&((depth==0)|(depth>near))
            im[shadow]*=shade[shadow,None]
            im[visible]=rgba[visible,:3][:,::-1]
            depth[visible]=car_z[visible]
            valid[visible]=True
            motion[visible]=True
        depth[~valid]=0
        self.depth.append(depth)
        self.ego.append(visible)
        disputed&=~visible
        self.guard.append(disputed)
        self.proxy.append(synthetic&~visible)
        self.values['withheld_pixels'].append(int(disputed.sum()))
        self.values['ego_pixels'].append(int(visible.sum()))
        self.values['proxy_pixels'].append(int(self.proxy[-1].sum()))

    def export(self,dest,stats):
        stats['v12']=dict(options=sorted(self.options),means={
            k:np.mean(v,axis=0).tolist() for k,v in self.values.items() if v})
        np.savez_compressed(dest/'support.npz',ego=self.ego,withheld=self.guard,proxy=self.proxy)
        return np.stack(self.depth)
