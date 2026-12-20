"""Procedural fastback proxy, in metres. Z forward and Y up."""
import numpy as np, cv2
from scipy.interpolate import PchipInterpolator
from numba import njit
from pathlib import Path
import argparse,subprocess
from rvr.geometry.road_view import W,H
SIZE=(2*W,2*H)
mesh=[]
def surface(points,kind,flip=1):
    h,w=points.shape[:2]
    du,dv=np.gradient(points,axis=(0,1))
    n=np.cross(du,dv)*flip
    n=n/(np.linalg.norm(n,axis=-1,keepdims=True)+1e-9)
    i=np.arange(h*w).reshape(h,w)[:-1,:-1].ravel()
    t=np.vstack([np.stack([i,i+1,i+w],1), np.stack([i+1,i+w,i+w+1],1)])
    mesh.append((points.reshape(-1,3),n.reshape(-1,3),t,np.full(h*w,kind)))
def tube(path,r,kind,n=8):
    path=np.asarray(path)
    d=np.gradient(path,axis=0)
    d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-9
    q=np.cross(d,[0.,1.,0.] if abs(d[:,1]).max()<.99 else [0.,0.,1.])
    q/=np.linalg.norm(q,axis=1,keepdims=True)+1e-9
    a=np.linspace(0,np.pi*2,n+1)[:,None,None]
    surface(path[None]+r*(np.cos(a)*q[None]+np.sin(a)*np.cross(d,q)[None]),kind)
def sphere(center,r,kind):
    b,a=np.mgrid[-1.57:1.57:14j,0:np.pi*2:24j]
    surface(np.stack([np.cos(a)*np.cos(b),np.sin(b),np.sin(a)*np.cos(b)],2)*r+center,kind,1)
def strip(vertices,kind,flip=1):
    line=np.array(vertices)
    v=np.linspace(0,1,7)[:,None,None]
    surface((1-v)*line[0]+v*line[1],kind,flip)
# long body sections z,width,shoulder,canopy,roof half-width
table=np.array([
[-2.37,.63,.70,.745,.54],[-2.33,.79,.87,.91,.63],[-2.24,.88,.966,1.03,.71],
[-2.13,.928,1.029,1.086,.758],[-1.91,.956,1.063,1.105,.771],[-1.64,.96,1.04,1.215,.759],
[-1.31,.968,1.016,1.368,.739],[-.79,.953,.996,1.519,.708],[-.38,.944,.989,1.579,.699],
[.08,.942,.976,1.575,.698],[.42,.942,.961,1.515,.706],[.88,.945,.942,1.329,.719],
[1.36,.956,.919,1.048,.769],[1.61,.954,.904,.956,.789],[2.,.922,.858,.871,.769],
[2.22,.843,.742,.775,.669],[2.345,.632,.603,.625,.599]])
profile=PchipInterpolator(table[:,0],table[:,1:])
def arch(z):
    d=np.abs(np.abs(z)-1.448)
    return np.where(d<.397,.341+np.sqrt(np.maximum(.397**2-d**2,0)),.173)
def sidepos(z,t,side):
    w,h,r,rw=profile(z).transpose(2,0,1)
    x=w-(1-t)**3*.076+.012*np.sin(t*3.14)
    y=arch(z)+(h-arch(z))*t
    rear=np.clip((-1.91-z)/.46,0,1)
    y+=.54*rear**4*(1-t)
    return np.stack([side*x,y,z+.108*rear],-1)
def top(z,u):
    w,h,r,rw=profile(z).transpose(2,0,1)
    return np.stack([rw*u,r-.054*u**2,z],-1)
def cabin(z,v,side):
    w,h,r,rw=profile(z).transpose(2,0,1)
    return np.stack([side*(w*(1-v)+rw*v-.024*np.sin(v*3.14)),h*(1-v)+(r-.054)*v,z],-1)
def roofpatch(back,front,width,kind,offset=0):
    z,u=np.mgrid[back:front:46j,-width:width:49j]
    q=top(z,u);q[:,:,1]+=offset
    surface(q,kind)
def make():
    mesh.clear()
    # 0 paint, 1 glass, 2 satin, 3 red, 4 led, 5 tire, 6 aluminum, 7 license
    roofpatch(-2.25,2.345,1.,0)
    roofpatch(-1.91,1.42,.949,1,.012)
    for zz in (-1.245,-.17,.73):
        u=np.linspace(-.954,.954,45)[None];a=top(zz+u**2*.048,u)[0];a[:,1]+=.014
        tube(a,.012,2)
    for sign in [-1,1]:
        z,t=np.mgrid[-2.37:2.345:500j,0:1:14j]
        surface(sidepos(z,t,sign),0,-sign)
        v,z=np.mgrid[0:1:7j,-2.25:2.345:160j]
        surface(cabin(z,v,sign),0,sign)
        for a,b in [(-1.64,.034),(.068,1.246)]:
            v,s=np.mgrid[.063:.938:12j,0:1:50j]
            z=a+(b-a)*s
            q=cabin(z,v,sign);q[:,:,0]+=sign*.009
            surface(q,1,sign)
        for s in [-1,1]:
            zz=1.448*s
            sphere([sign*.807,.229,zz],[.128,.224,.271],5)
            t=np.linspace(0,np.pi,60);z=zz+.397*np.cos(t)
            tube(np.stack([sign*(profile(z)[:,0]-.052),.34+.397*np.sin(t),z],1),.016,2)
            a,b=np.mgrid[0:2*np.pi:52j,-np.pi:np.pi:16j]
            r=.284+.066*np.cos(b)
            surface(np.stack([sign*(.814+.124*np.sin(b)),.35+r*np.cos(a),zz+r*np.sin(a)],2),5,sign)
            for radius,x,mat in [(.283,.914,2),(.268,.921,6),(.248,.924,2),(.099,.93,6)]:
                a,r=np.mgrid[0:np.pi*2:45j,0:radius:4j]
                surface(np.stack([sign*(x+r*0),.35+r*np.cos(a),zz+r*np.sin(a)],2),mat,-sign)
            for a in np.arange(24)*np.pi/12:
                v=np.linspace(0,.26,10);ang=a+v*.7
                tube(np.stack([sign*(.928+v*0),.35+v*np.cos(ang),zz+v*np.sin(ang)],1),.012,8)
        for z in [-.93,.075,1.008]:
            t=np.linspace(0,1,16)[None];a=sidepos(t*0+z,t,sign)[0];a[:,0]+=.004*sign
            tube(a,.005,2)
        for z in [-.75,.24]:
            tube(np.array([[.963*sign,.902,z],[.963*sign,.907,z+.158]]),.014,2)
        tube(np.array([[.934*sign,1.,.843],[1.065*sign,1.079,.841]]),.032,2)
        sphere([1.038*sign,1.083,.84],[.117,.068,.089],2)
        sphere([1.046*sign,1.104,.845],[.114,.048,.089],0)
        tube(np.array([[.901*sign,.178,-1.042],[.901*sign,.178,1.035]]),.038,2)
    # Rear bumper and softly crowned boot lid
    ys=np.array([.168,.217,.315,.375,.49,.578,.665,.747,.845,.93,1.046,1.09])
    widths=[.784,.823,.889,.891,.91,.917,.896,.874,.868,.84,.799,.797]
    zs=[-2.169,-2.311,-2.37,-2.375,-2.4,-2.381,-2.336,-2.353,-2.36,-2.334,-2.272,-2.232]
    def tail(lo,hi,mat,off):
        y,u=np.mgrid[lo:hi:21j,-1:1:69j]
        x=u*PchipInterpolator(ys,widths)(y)
        z=PchipInterpolator(ys,zs)(y)+.176*u**4-off
        surface(np.stack([x,y,z],2),mat)
    tail(.168,1.09,0,0);tail(.168,.361,2,.013)
    a=np.linspace(-.8,.8,48)
    tube(np.stack([a,1.082-.044*a*a,-2.255+.164*a**4],1),.021,2)
    tube(np.array([[-.253,1.094,-1.93],[.253,1.094,-1.93]]),.015,4)
    # dark tail panel and light signatures
    for s in [-1,1]:
        a=np.linspace(.313,.906,44)
        z=-2.382+.174*(a/.891)**4
        y=.852+.056*np.sin((a-.28)*3.75)
        for delta,thick,m,off in [(0,.064,2,0),(.009,.045,3,-.023),(.022,.014,4,-.059)]:
            tube(np.stack([s*a,y+delta,z+off],1),thick,m)
        a=np.linspace(.616,.876,20)
        tube(np.stack([s*a,.836+.015*a,-2.441+.172*(a/.891)**4],1),.014,4)
        tube(np.array([[s*.71,.397,-2.351],[s*.835,.411,-2.287]]),.021,3)
    for w,y,z,m in [(.281,.575,-2.421,2),(.222,.584,-2.441,7)]:
        strip([[[-w,y-.075,z],[w,y-.075,z]],[[-w,y+.075,z],[w,y+.075,z]]],m)
    for i in range(-3,4):
        tube(np.array([[i*.052,.554,-2.446],[i*.052+.009,.614,-2.446]]),.008,2)
    for x in np.linspace(-.147,.147,6):
        tube(np.array([[x-.012,.855,-2.379],[x+.012,.855,-2.379]]),.008,6)
    sphere([0,.80,-.63],[.083,.104,.21],0)
    # rounded roof fin
    sphere([0,1.537,-.77],[.036,.059,.106],0)
    m=[];n=0
    for x,nor,t,k in mesh:
        m.append((x,nor,t+n,k));n+=len(x)
    return [np.concatenate(col) for col in zip(*m)]
@njit(cache=True)
def paint(tris,uv,depth,colors,frame,buf):
    H,W=frame.shape[:2]
    for i,j,k in tris:
        ax,ay=uv[i];bx,by=uv[j];cx,cy=uv[k]
        den=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
        if abs(den)<.0001:continue
        for y in range(max(0,int(min(ay,by,cy))),min(H,int(max(ay,by,cy))+1)):
            for x in range(max(0,int(min(ax,bx,cx))),min(W,int(max(ax,bx,cx))+1)):
                a=((by-cy)*(x-cx)+(cx-bx)*(y-cy))/den
                b=((cy-ay)*(x-cx)+(ax-cx)*(y-cy))/den
                c=1-a-b
                if min(a,b,c)<-.00001:continue
                d=depth[i]*a+depth[j]*b+depth[k]*c
                if d>=buf[y,x]:continue
                buf[y,x]=d
                for ch in range(3):frame[y,x,ch]=colors[i,ch]*a+colors[j,ch]*b+colors[k,ch]*c
                frame[y,x,3]=255
def shade(x,n,k,o,body_color=None):
    v=o-x;v/=np.linalg.norm(v,axis=1,keepdims=True)
    cos=np.sum(v*n,1,keepdims=True)
    n=np.where(cos<0,-n,n);cos=np.abs(cos)
    R=2*cos*n-v
    sky=np.clip((R[:,1:2]-.13)*4.1,0,1)
    level=R[:,1:2]+.085*np.sin(10*R[:,0:1])+ .03*np.cos(30*R[:,2:3])
    l=np.clip((level-.13)*7,0,1)
    spec=np.exp(-np.square((level-.27)/.045))
    env=(np.array([.58,.69,.81])*sky+.15)*l+spec*.66
    fres=.13+.87*(1-cos)**3
    diffuse=.24+.65*np.clip(n@np.array([-.38,.79,-.32]),0,1)[:,None]+.16*np.clip(n[:,1:2],0,1)
    base=np.array([[16,61,57],[12,17,23],[14,17,20],[146,8,12],[255,21,11],[21,23,24],[167,171,175],[122,204,161]])
    base=np.vstack([base, [84,90,97]])
    if body_color is not None:base[0]=np.clip(body_color,0,255)
    factor=np.array([1.34,1.96,.3,.58,.18,.12,.57,.3,.21])
    col=base[k]*diffuse+242*env*fres*factor[k,None]
    col[k==4]=[255,43,25];col[k==3]+=np.array([49,2,0]);col[k==7]=[123,181,153]
    return np.clip(col,0,255)
def draw(data,pose,scale=4,*,with_depth=False,body_color=None):
    x,n,tris,k=data
    org=pose[:3,3].copy();org[1]*=-1
    a=((x-org)*np.array([1,-1,1]))@pose[:3,:3]
    uv=(a[:,:2]/a[:,2:]*W*.785+[W/2,H/2])*scale
    rgba=np.zeros((H*scale,W*scale,4),np.uint8)
    depth=np.full((H*scale,W*scale),1e4,np.float32)
    col=shade(x,n,k,org,body_color)
    paint(tris,uv,a[:,2],col,rgba,depth)
    return (rgba,depth) if with_depth else rgba

def plane(im,pose):
    # Ground-plane shadow in world coordinates. Ambient occlusion and softer cast shadow.
    h,w=im.shape[:2]
    y,x=np.mgrid[0:h:3,0:w:3].astype('f')
    r=np.stack([(x-w/2)/(w*.785),(y-h/2)/(w*.785),np.ones_like(x)],-1)@pose[:3,:3].T
    d=-pose[1,3]/np.maximum(.02,r[:,:,1])
    X=r[:,:,0]*d+pose[0,3];Z=r[:,:,2]*d+pose[2,3]
    def f(a,b,rx,rz,sm):
        u=np.maximum(abs(a)-rx,0)
        v=np.maximum(abs(b)-rz,0)
        return np.exp(-(u*u+v*v)/(sm*sm))
    sh=1.-.76*f(X,Z,.84,2.06,.29)
    sh*=1.-.18*f(X,Z,.82,2.17,.53)
    for s in (-1,1):
        for z in (-1.45,1.45):sh*=1-.54*f(X-s*.85,Z-z,.094,.16,.13)
    return im*cv2.resize(sh,(w,h),interpolation=cv2.INTER_LINEAR)[:,:,None]

def composite(frame,car,pose):
    c=cv2.resize(car,SIZE,interpolation=cv2.INTER_AREA).astype('f')
    a=c[:,:,3:]/255.
    front=c[:,:,2::-1]*np.array([.89,.96,1.06])+12*a
    bg=cv2.resize(frame,SIZE,interpolation=cv2.INTER_CUBIC).astype('f')
    bg=1.14*bg-.14*cv2.GaussianBlur(bg,(7,7),1.6)
    out=plane(bg,pose)*(1-a)+front
    return np.clip((out-95)*1.045+100,0,255).astype('uint8')

def compose(source,poses,dest):
    if source.resolve()==dest.resolve():raise ValueError('Output would overwrite input')
    local=np.load(poses)['local']
    cap=cv2.VideoCapture(str(source))
    if not cap.isOpened():raise OSError(source)
    model=make()
    dest.parent.mkdir(parents=True,exist_ok=True)
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not fps>0 or len(local)!=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
        cap.release()
        raise ValueError('Need one local camera transform per frame and a valid frame rate')
    cmd=['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','bgr24',
         '-s',f'{SIZE[0]}x{SIZE[1]}','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264',
         '-crf','16','-threads','4','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
    try:
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as writer:
            for pose in local:
                ok,im=cap.read()
                if not ok or im.shape[:2]!=(H,W):raise ValueError('Expected 640x368 frames')
                car=draw(model,pose,scale=2)
                writer.stdin.write(composite(im,car,pose).tobytes())
        if writer.returncode:raise RuntimeError('FFmpeg encode failed')
    finally:cap.release()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('source',type=Path)
    ap.add_argument('poses',type=Path)
    ap.add_argument('dest',type=Path)
    args=ap.parse_args()
    cv2.setNumThreads(4)
    compose(args.source,args.poses,args.dest)
