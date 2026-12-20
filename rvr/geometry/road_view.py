"""Compose projected driving views from per-camera BGR arrays and geometry passes."""
from pathlib import Path
import argparse, json
import cv2
import numpy as np
from numba import njit
from rvr.geometry.road_cameras import radial_fit,radial_grid,rectify
from rvr.geometry.road_motion import intrinsic,estimate,metric_depth,fit_scale,rolling_scale,history_poses
from rvr.geometry.surround import associate,excluded,RearBlend,contact_depth
from rvr.geometry.view_support import distant_fill,load_moge,moge_geometry,locked_motion,refine_boundaries

H,W=368,640
DST=np.array([[502.4,0,320],[0,502.4,184],[0,0,1]],'f')
def pose(x,h,z,yaw=0,pitch=0):
    a,b=np.cos(yaw),np.sin(yaw)
    c,s=np.cos(pitch),np.sin(pitch)
    return np.array([[a,-b*s,b*c,x],[0,c,s,-h],[-b,-a*s,a*c,z],[0,0,0,1]],'f')

def chase(name,t):
    arc=np.deg2rad(12 if name=='public' else -8 if name=='dawn' else -12)*np.sin(np.pi*t)**2
    return pose(10.55*np.sin(arc),4.12,-10.55*np.cos(arc),-.84*arc,.202)

@njit(cache=True)
def scatter(img,depth,dynamic,transform,K,out,zb,mask,age):
    # Lexicographic z-buffer. Age wins over distance; moving points only from current frame.
    f=K[0,0]
    for y in range(depth.shape[0]):
        for x in range(depth.shape[1]):
            d=depth[y,x]
            if not np.isfinite(d) or d<=0 or (age>0 and dynamic[y,x]):continue
            a=(x-K[0,2])*d/f;b=(y-K[1,2])*d/K[1,1]
            z=transform[2,0]*a+transform[2,1]*b+transform[2,2]*d+transform[2,3]
            if z<1.5 or z>350:continue
            u=(transform[0,0]*a+transform[0,1]*b+transform[0,2]*d+transform[0,3])*502.4/z+320
            v=(transform[1,0]*a+transform[1,1]*b+transform[1,2]*d+transform[1,3])*502.4/z+184
            if not (0<=u<639 and 0<=v<367):continue
            j=int(u+.5);i=int(v+.5)
            if z+age*400>=zb[i,j]:continue
            zb[i,j]=z+age*400
            mask[i,j]=dynamic[y,x]
            for c in range(3):out[i,j,c]=img[y,x,c]

def fade(x):return np.clip(x,0,1)

def close_holes(im,hit,ks=5):
    kernel=np.ones((ks,ks),'uint8')
    small=(cv2.morphologyEx(hit.astype('uint8'),cv2.MORPH_CLOSE,kernel)>0)&~hit
    density=cv2.GaussianBlur(hit.astype('f'),(7,7),1.4)
    small&=density>.07
    val=cv2.GaussianBlur(im,(7,7),1.4)/np.maximum(.001,density[...,None])
    im[small]=val[small]
    hit|=small

@njit(cache=True)
def ground(X,Z,video,obstacles,i,inverses,f,cy):
    # Inverse-map the near ground plane through the actual relative vehicle transforms.
    result=np.zeros((len(X),4),np.float32)
    for k in range(len(X)):
        for lag in range(len(inverses)):
            m=inverses[lag]
            z=m[2,0]*X[k]+m[2,2]*Z[k]+m[2,3]
            if z<2:continue
            x=m[0,0]*X[k]+m[0,2]*Z[k]+m[0,3]
            u=320+f*x/z
            v=cy+f*1.37/z
            if not (7<u<632 and cy+24<v<416):continue
            a=int(u);b=int(v)
            if obstacles[i-lag,b,a]:continue
            goal=max(f*1.37/106.,f*abs(x)/240.)
            weight=np.exp(-((z-goal)/max(2.5,goal*.28))**2)
            weight*=min(1.,(416-v)/36)*min(1.,(312-abs(u-320))/42)
            for c in range(3):
                row=video[i-lag,b,a,c]*(1-u+a)+video[i-lag,b,a+1,c]*(u-a)
                nxt=video[i-lag,b+1,a,c]*(1-u+a)+video[i-lag,b+1,a+1,c]*(u-a)
                result[k,c]+=weight*(row*(1-v+b)+nxt*(v-b))
            result[k,3]+=weight
    return result

def fuse(camera,X,Z,valid,im,motion,frames,tracks,i,blender=None,road=None,geometry=None):
    # Approximate lens models for the specific resized TeslaCam fixture. Only fill gaps.
    side=-1 if camera.startswith('left') else 1
    if camera=='back':
        theta=np.arctan2(X,-2.3-Z)
        u=320-220*theta
        v=92+235*np.arctan2(.98,np.hypot(X,Z+2.3))+60*theta**2
        usable=(Z<-2.7)&(abs(X)<1.5)&(v<360)
    elif camera.endswith('repeater'):
        a=X*side-.9;b=1.35-Z
        u=320-side*306*(np.arctan2(a,b)-.91)
        v=246+308*np.arctan2(.8,np.hypot(a,b))
        usable=(a>.12)&(Z<1.75)&(Z>-9)&(abs(X)<5.5)
    else:
        a=side*X-.91
        co,si=float(np.cos(1.23)),float(np.sin(1.23))
        s=np.maximum(.1,a*si+Z*co)
        u=320+side*342*(a*co-Z*si)/s
        v=194+342*1.28/s
        usable=(a>1.2)&(Z>-.9)&(Z<14)&(abs(X)<11.)
    usable&=(u>30)&(u<610)&(v>40)&(v<440)
    if road is not None:
        usable&=cv2.remap(road.astype('f'),u,v,cv2.INTER_LINEAR)>.999
    sample=cv2.remap(frames[camera][i],u,v,cv2.INTER_LINEAR)
    obj=cv2.remap(tracks[camera][i],u,v,cv2.INTER_NEAREST)>0
    if geometry is not None:
        overlap=usable&valid&~motion&~obj&(np.abs(X)<5.5)&(Z<10)
        sample=geometry.balance(camera,im,sample,overlap)
    # Do not flatten vehicles onto asphalt.
    use=usable&(~valid)&(~obj)&(~motion)
    if camera=='back':
        if blender is not None:return blender.apply(im,sample,valid,usable&~motion&~obj,X,Z)
        use|=usable&(~motion)&(~obj)&(Z<-3.1)&(abs(X)<1.12)
    im[use]=sample[use];valid[use]=True
    return use.sum()

def pillar_fg(camera,tracks,side_depth,i,links):
    dp=side_depth[camera][i]
    seg=tracks[camera][i,:440]>0
    for key in excluded(links,i,camera):seg&=tracks[camera][i,:440]!=key
    if seg.sum()<800:return None
    scale=np.median(dp[317:,380:610]/np.arange(123,246)[:,None])
    inv=dp/max(scale,1.e-6)
    fg=seg&(inv>85)
    if fg.sum()<450:return None
    return fg,inv

def pillar_objects(camera,frames,layer,i,target,im,valid,motion,labels,links,updates=()):
    if layer is None:return 0
    side=1 if camera.startswith('right') else -1
    fg,inv=layer
    # Side cameras can see vehicles outside the forward field. Keep current-frame hits only.
    z=np.where(fg,342*1.28/np.maximum(inv,1),0).astype('f')
    if links:contact_depth(z,labels[camera][i,:440],links,camera,i)
    for surface,delta,same in updates:
        if camera==surface.link['camera']:
            surface.pillar_depth(delta,labels[camera][i,:440],z)
    view=pose(side*.91,1.28,0.,side*1.23)
    hit=np.zeros_like(valid);pix=np.zeros_like(im)
    zb=np.full(valid.shape,1.e5,'f')
    scatter(frames[camera][i],z,fg,np.linalg.inv(target)@view,intrinsic(342,194),pix,zb,hit,0)
    close_holes(pix,hit)
    use=hit&~motion
    for surface,delta,same in updates:
        if camera!=surface.link['camera']:continue
        own=labels[camera][i,:440]==surface.link['pillar']
        if np.all(own[z>0]):same|=use
        else:
            visible=surface.visible(frames[camera][i],z,own,np.linalg.inv(target)@view,
                                    intrinsic(342,194),zb,scatter)
            same|=use&visible
    im[use]=pix[use];valid[use]=True;motion[use]=True
    return int(use.sum())

def prepare(root,clip,mode,preview=False,align=False,v4=False,rolling=False,complementary=False,
            frames_out=None,lock_to=None,edge_history=False,no_pillars=False,handoff=False,
            side_depth_fill=False,single_surface=False,wide_history=False,v12=(),out=None):
    geometry=None
    if v12:
        from rvr.geometry.geometry_v12 import Geometry,gaps,supported,observed_depth
        geometry=Geometry(v12)
    if wide_history and not edge_history:raise ValueError('--wide-history requires --edge-history')
    if side_depth_fill and (clip!='public' or no_pillars or not v4):
        raise ValueError('--side-depth-fill requires public with --v4 and both pillars')
    if single_surface and not handoff:raise ValueError('--single-surface requires --handoff')
    if no_pillars and clip!='public':raise ValueError('Only the public six-camera rig has pillars')
    if handoff and (clip!='public' or not complementary or no_pillars):
        raise ValueError('--handoff requires public, --v4, --complementary and both pillars')
    if rolling and not align:raise ValueError('--rolling requires --align')
    if complementary and not v4:raise ValueError('--complementary requires --v4')
    src=root.parent/'v2'/clip
    work=root/clip
    dest=work/(mode+('_aligned' if align else '')+('_v4' if v4 else '')+('_rolling' if rolling else '')
               +('_both' if complementary else '')+('_v5' if edge_history else '')
               +('_locked' if lock_to else '')+(f'_{frames_out}' if frames_out else '')
               +('_four' if no_pillars else '')+('_handoff' if handoff else '')
               +('_side' if side_depth_fill else '')+('_single' if single_surface else '')
               +('_wide' if wide_history else ''))
    if out is not None:dest=Path(out)
    elif geometry:dest=dest.with_name(dest.name+'_v12_'+'_'.join(sorted(geometry.options)))
    if lock_to and dest.resolve()==(work/lock_to).resolve():
        raise ValueError('Do not overwrite the locked reference scene')
    dest.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(4);cv2.setRNGSeed(43)
    cams=['front','back','left_repeater','right_repeater']
    if clip=='public' and not no_pillars:cams+=['left_pillar','right_pillar']
    frames={k:np.load(src/(k+'.npy'),mmap_mode='r') for k in cams}
    labels={k:np.load(work/(k+'_tracks.npy'),mmap_mode='r') for k in cams}
    side_depth={}
    if side_depth_fill:
        from rvr.geometry.side_geometry import side_geometry,project_static
        lifted_counts=[]
    for k in cams:
        if k.endswith('pillar'):
            path=work/(k+'_vda.npy')
            if side_depth_fill and not path.exists():raise FileNotFoundError(path)
            side_depth[k]=np.load(path if v4 and path.exists() else src/(k+'_depth.npy'),mmap_mode='r')
    if frames_out is not None:
        if frames_out>len(frames['front'])-18 or frames_out<17:raise ValueError('Invalid output length')
        frames={k:v[:frames_out+18] for k,v in frames.items()}
        labels={k:v[:frames_out+18] for k,v in labels.items()}
    video=frames['front']
    n=len(video)-18
    if n<17 or n%20!=17:raise ValueError('Expected 18 pre-roll frames and 17 + 20k output frames')
    links=associate(frames,labels) if v4 else []
    suppress=() if complementary else links
    blender=RearBlend() if v4 else None
    instances=labels['front'][:,:440]
    dyn=instances>0
    rad=radial_fit(video[::4])
    if lock_to:
        ref_info=json.loads((work/lock_to/'stats.json').read_text())
        rad=ref_info['radial']
    f=490.
    if (work/'da3.npz').exists():
        da=np.load(work/'da3.npz')
        fx=np.median(da['K'][:,0,0])
        if 300<fx<1250:f=float(fx)
    if lock_to:f=float(ref_info['focal'])
    K=intrinsic(f)
    if mode in ('da3','hybrid'):
        inv=1./np.maximum(da['depth'][:len(video)],1.e-5)
    elif mode=='moge':
        inv=load_moge(work/'moge3.npz',len(video))
    elif mode=='vda':
        inv=np.load(work/'front_vda.npy',mmap_mode='r')[:len(video)]
    else:
        inv=np.load(src/'depth.npy',mmap_mode='r')[:len(video)]
    if rad['accepted']:
        maps=radial_grid(rad['k'])
        video=rectify(video,maps)
        remap=tuple(m[:440] for m in maps)
        instances=rectify(instances,remap,True)
        dyn=instances>0
        inv=rectify(inv,remap)
    if mode in ('da3','moge','hybrid'):
        vda=np.load(work/'front_vda.npy',mmap_mode='r')[:len(video)]
        if rad['accepted']:vda=rectify(vda,remap)
        far=metric_depth(vda,dyn,K)
        if mode!='moge':
            depth=metric_depth(inv,dyn,K)
        if mode in ('moge','hybrid'):
            if mode=='hybrid':
                inv=load_moge(work/'moge3.npz',len(video))
                if rad['accepted']:inv=rectify(inv,remap)
            detail,moge_fraction=moge_geometry(inv,far,dyn,K)
            if mode=='moge':depth=detail
            else:
                for j in range(len(depth)):
                    depth[j]=refine_boundaries(depth[j],detail[j],inv[j]>0,dyn[j])
            del detail
        # Reject windshield/sky depth failures when the video estimator independently sees infinity.
        depth[:,:188]=np.where((far[:,:188]>120)&(~dyn[:,:188]),far[:,:188],depth[:,:188])
        del far,vda
    else:depth=metric_depth(inv,dyn,K)
    del inv
    for i,m in enumerate(instances):
        for key in np.unique(m):
            if not key:continue
            region=m==key
            z=depth[i][region]
            if len(z)<18:continue
            med=np.median(z)
            depth[i][region]=np.clip(z,med*.88,med*1.12)
    if lock_to:
        world,pnp,local,ref=locked_motion(work/lock_to,clip,video)
        info=dict(speed=ref['speed'],heading=ref['heading'],locked_to=lock_to)
    else:
        world,info,pnp=estimate(video,depth,K,dyn,src)
        local=np.stack([chase(clip,(k%56)/56) for k in range(n)])
    if mode in ('moge','hybrid'):info['moge_valid_fraction_before_sky']=moge_fraction
    info.update(clip=clip,mode=mode,focal=f,radial=rad,cameras=cams)
    print(info)
    front=world@pose(0,1.37,.7)
    # Separate visual reconstruction units from metric poses passed to DriveRender.
    # Initialize on pre-roll. Optional rolling updates use only preceding step pairs.
    units=world.copy()
    if align:
        if not info['speed']:raise ValueError('Scale alignment requires wheel-speed integration')
        factor=fit_scale(pnp[:17,0],np.diff(np.load(src/'travel2.npy'))[:17])
        info['meters_per_unit']=factor
        units[:,:3,3]/=factor
        if rolling:
            scales=rolling_scale(pnp[:,0],np.diff(np.load(src/'travel2.npy')[:len(video)]))
            info['rolling_range']=[float(scales.min()),float(scales.max())]
            units=history_poses(world,scales)
    visual_front=units@pose(0,1.37,.7)
    if 'filter' in v12:
        for j,z in enumerate(depth):
            keep=supported(z,dyn[j])
            geometry.values['filtered_pixels'].append(int(((z>0)&~keep).sum()))
            z[~keep]=0
    if geometry and geometry.options.intersection(('guard','proxy')):
        # Initialize the track only with the two real observations before the clip.
        blank=np.zeros((H,W),bool)
        for j in (16,17):
            geometry.protect(j,instances[j],depth[j],K,np.linalg.inv(local[0])@pose(0,1.37,.7),
                             DST,np.zeros((H,W),'f'),blank,blank)
    surfaces=[]
    if handoff:
        from rvr.geometry.vehicle_handoff import estimate_surface,fill_surface
        for link in links:
            surface=estimate_surface(link,instances,video,depth,K)
            if surface is not None:surfaces.append(surface)
        info['tracked_surfaces']=len(surfaces)
        reused=[]
    occ=np.stack([cv2.dilate(m.astype('uint8'),np.ones((47,25),'uint8'))>0 for m in dyn])
    Y=np.arange(440,dtype='f')[None,:,None]
    occ|=depth*(Y-240)<f*1.37*.81
    targets=world[18:]@local
    v,u=np.mgrid[:H,:W].astype('f')
    rays=np.stack([(u-320)/502.4,(v-184)/502.4,np.ones_like(u)],-1)
    result=[];masks=[];dynamics=[];hist=[];sides=[]
    edge_stats=[]
    if edge_history:
        old_masks=np.array([cv2.dilate(m.astype('uint8'),np.ones((47,39),'uint8'))>0 for m in dyn])
        rows=340 if wide_history else 246
        old_depth=np.where((depth[:,:rows]>6)&(~old_masks[:,:rows]),depth[:,:rows],0.)
    for k in (sorted({0,n//2,n-1}) if preview else range(n)):
        i=k+18
        target=local[k]
        im=np.zeros((H,W,3),'f')
        zb=np.full((H,W),1e6,'f')
        motion=np.zeros((H,W),bool)
        w2t=np.linalg.inv(units[i]@target)
        layers={c:pillar_fg(c,labels,side_depth,i,suppress) for c in side_depth}
        current=depth[i]
        for link in suppress:
            cam=link['camera']
            if i not in link['overlap'] or i<link['switch'] or layers[cam] is None:continue
            if (layers[cam][0]&(labels[cam][i,:440]==link['pillar'])).sum()>=450:
                current=current.copy()
                current[instances[i]==link['front']]=0
        for age in range(6):
            j=i-age
            scatter(video[j],depth[j] if age else current,dyn[j] if not age else cv2.dilate(dyn[j].astype('uint8'),np.ones((45,25),'uint8'))>0,
                    w2t@visual_front[j],K,im,zb,motion,age)
            if age==0:
                hit=zb<400
                initial=hit.copy()
                close_holes(im,hit,3)
                zb[hit&~initial]=375
                if 'gaps' in v12:eligible=gaps(hit)
        if 'gaps' in v12:
            rejected=(zb>=400)&(zb<1e4)&~eligible
            im[rejected]=0
            zb[rejected]=1e6
            geometry.values['rejected_history'].append(int(rejected.sum()))
        valid=zb<1e4
        added=0
        if edge_history:
            # Older static evidence is restricted to off-axis background. Do not
            # overwrite recent observations or the road near the moving car.
            older=np.zeros_like(im)
            age_z=np.full((H,W),1e6,'f')
            static=np.zeros_like(motion)
            for age in (6,7,8,9,10,12,14,16,18):
                j=i-age
                scatter(video[j],old_depth[j],old_masks[j],w2t@visual_front[j],
                        K,older,age_z,static,age)
            support=age_z<1e4
            dense=cv2.boxFilter(support.astype('f'),-1,(5,5))>.42
            side_band=(abs(u-320)>118)&(v<136)
            if wide_history:
                # Carry earlier front observations down to the shoulders.
                # Avoid the immediate footprint of the car and the center lanes.
                side_band|=(v>=136)&(v<256)&(abs(u-320)>132+.42*(v-136))
            use=support&dense&(~valid)&side_band
            if 'gaps' in v12:use&=eligible
            im[use]=older[use]
            valid|=use
            zb[use]=age_z[use]
            added=int(use.sum())
        hist.append(float(((zb>399)&valid).mean()))
        close_holes(im,valid)
        motion=cv2.morphologyEx(motion.astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,5),'uint8')).astype(bool)&valid
        o=target[:3,3]
        D=rays@target[:3,:3].T
        scale=-o[1]/np.maximum(.001,D[:,:,1])
        X=o[0]+scale*D[:,:,0];Z=o[2]+scale*D[:,:,2]
        sky_count,outside=distant_fill(im[:76],valid[:76],D[:76],video[i],depth[i],dyn[i],f)
        edge_stats.append([added,sky_count,outside])
        region=(abs(X)<5.8)&(Z>-5.)&(Z<12.)&~motion
        if clip=='dawn':region&=X>-2.64
        m=np.linalg.inv(visual_front[i-18:i+1][::-1])@units[i]
        mix=ground(X[region],Z[region],video,occ,i,m,f,240.)
        wt=mix[:,3];new=mix[:,:3]/np.maximum(.00001,wt[:,None])
        a=fade(wt/.15)*fade((11-Z[region])/3)*fade((5.8-abs(X[region]))/1.55)
        a[(zb[region]<scale[region]-1.2)]=0.
        a[(~valid[region])&(a>.12)]=1.
        im[region]+=(new-im[region])*a[:,None];valid[region]|=a>.65
        if geometry:
            measured=observed_depth(zb)
            road_idx=np.where(region)
            replace=(road_idx[0][a>.65],road_idx[1][a>.65])
            measured[replace]=scale[replace]
            original_motion=motion.copy()
        updates=[]
        for surface in surfaces:
            rel=units[surface.anchor,:3,:3].T@units[i,:3,:3]
            side=labels[surface.link['camera']][i]
            delta=surface.translation(i,instances[i],side,np.arctan2(rel[0,2],rel[2,2]))
            if delta is not None:
                visible=surface.visible(video[i],current,instances[i]==surface.link['front'],
                                        w2t@visual_front[i],K,zb,scatter)
                updates.append((surface,delta,visible&motion))
        obs=[]
        roads={}
        if side_depth_fill:
            lifted=[]
            for camera,depth_seq in side_depth.items():
                z,road=side_geometry(depth_seq[i],labels[camera][i,:440])
                roads[camera]=road
                sign=1 if camera=='right_pillar' else -1
                matrix=np.linalg.inv(target)@pose(sign*.91,1.28,0.,sign*1.23)
                lifted.append(project_static(frames[camera][i],z,matrix,intrinsic(342,194),
                                               im,valid,motion,scatter,close_holes))
            lifted_counts.append(lifted)
        for camera in cams[1:]:
            count=fuse(camera,X,Z,valid,im,motion,frames,labels,i,blender,roads.get(camera),geometry)
            if camera in side_depth:
                count+=pillar_objects(camera,frames,layers[camera],i,target,im,valid,motion,
                                      labels,links if complementary else (),updates)
            obs.append(int(count))
        sides.append(obs)
        if handoff:
            reused.append(np.zeros_like(motion))
            for surface,delta,same in updates:
                fill_surface(surface,delta,w2t@visual_front[i],im,valid,motion,zb,scatter,close_holes,
                             same,reused[-1],single_surface)
        im[~valid]=0
        close_holes(im,valid)
        if geometry:
            measured[motion&~original_motion]=0
            geometry.finish(i,im,valid,motion,measured,target,instances[i],current,K,
                            w2t@visual_front[i],DST)
        im=np.clip(im,0,255).astype('uint8')
        if k%28==0:
            cv2.imwrite(str(dest/f'warp{k}.jpg'),im)
            vis=im.copy();vis[motion]=[40,100,255]
            cv2.imwrite(str(dest/f'motion{k}.jpg'),vis)
        result.append(im);masks.append(valid);dynamics.append(motion)
    if preview:return
    info.update(edge_history=edge_history,upper_pixels_per_frame=dict(zip(
        ['history','far','outside_front'],np.mean(edge_stats,0).astype(int).tolist())))
    np.save(dest/'front_z.npy',depth)
    if side_depth_fill:info['side_lifted_pixels']=dict(zip(side_depth,np.mean(lifted_counts,0).tolist()))
    if single_surface:info['single_surface']=True
    if wide_history:info['wide_history']=True
    if handoff:
        np.save(dest/'reused.npy',np.stack(reused))
        info['reused_pixels']=[int(m.sum()) for m in reused]
    if v4:
        info.update(frames=n,links=links,complementary=complementary,overlap_count=len(blender.errors),
                    rear_error_before_after=np.mean(blender.errors,0).tolist() if blender.errors else None)
    info.update(coverage=float(np.mean(masks)),motion=float(np.mean(dynamics)),history=float(np.mean(hist)),
                side_pixels=dict(zip(cams[1:],np.mean(sides,0).astype(int).tolist())))
    cropped=K.copy();cropped[1,2]-=56
    extra={'target_depth':geometry.export(dest,info)} if geometry else {}
    np.savez(dest/'scene.npz',rgb=video[18:,56:424,:,::-1],warp=np.stack(result)[...,::-1],motion=dynamics,
             valid=masks,K=cropped,target_K=DST,c2w=front[18:],target_c2w=targets,**extra)
    np.savez(dest/'poses.npz',world=world,front=front,pnp=pnp,local=local)
    (dest/'stats.json').write_text(json.dumps(info,indent=2))
    print(info)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('clips',nargs='+')
    p.add_argument('--depth',choices=['vda','da3','v2','moge','hybrid'],default='da3')
    p.add_argument('--frames',type=int,help='Only project the first 17 + 20k output frames')
    p.add_argument('--lock-to',help='Existing scene directory name under each clip to reuse camera and odometry')
    p.add_argument('--edge-history',action='store_true',help='Use longer static observations in the upper corners')
    p.add_argument('--no-pillars',action='store_true',help='Remove B pillars on the same public clip for a paired control')
    p.add_argument('--handoff',action='store_true',help='Offline experimental moving surface for linked front/pillar tracks')
    p.add_argument('--side-depth-fill',action='store_true',help='Separate B-pillar road and lifted static points using VDA')
    p.add_argument('--single-surface',action='store_true',help='Reject secondary same-track silhouettes during --handoff')
    p.add_argument('--wide-history',action='store_true',help='Extend --edge-history to missing static road shoulders')
    p.add_argument('--preview',action='store_true')
    p.add_argument('--v4',action='store_true',help='Blend rear pavement and associate front/pillar vehicle tracks')
    p.add_argument('--rolling',action='store_true',help='Update scale from earlier speed and visual steps (requires --align)')
    p.add_argument('--complementary',action='store_true',help='Keep both cropped fragments during a V4 handoff')
    p.add_argument('--align',action='store_true',help='Fit world-to-history scale on the 18 pre-roll frames')
    p.add_argument('--root',type=Path,default=Path('tmp/tesla/v3'))
    from rvr.geometry.geometry_v12 import OPTIONS
    p.add_argument('--v12',nargs='+',default=[],choices=OPTIONS)
    p.add_argument('--out',type=Path,help='Output directory for one clip')
    a=p.parse_args()
    if a.out and len(a.clips)!=1:p.error('--out requires a single clip')
    for clip in a.clips:
        prepare(a.root,clip,a.depth,a.preview,a.align,a.v4,a.rolling,a.complementary,
                a.frames,a.lock_to,a.edge_history,a.no_pillars,a.handoff,a.side_depth_fill,a.single_surface,
                a.wide_history,a.v12,a.out)
