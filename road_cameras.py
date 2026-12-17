"""Estimate radial distortion from straight contours, plus independent board calibration."""
import argparse
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import minimize_scalar

def radial_fit(images):
    """Fit division-model straightness in normalized radius, reserve odd samples for validation."""
    sets=[[],[]]
    for i,image in enumerate(images):
        edges=cv2.Canny(cv2.GaussianBlur(image,(5,5),1),55,140)
        contours=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0]
        for contour in contours:
            if len(contour)<100:continue
            pts=contour[:,0].astype('f')
            for start in range(0,len(pts)-99,128):
                q=pts[start:start+170:4]
                if np.linalg.norm(q[-1]-q[0])<92:continue
                r=(q-[320,240])/320
                if np.linalg.norm(r.mean(0))<.47:continue
                _,sv,_=np.linalg.svd(r-r.mean(0),full_matrices=False)
                if sv[1]/sv[0]>.06:continue
                sets[i%2].append(r)
    def loss(k,lines):
        residual=[]
        for q in lines:
            rect=q/(1.+k*(q*q).sum(1,keepdims=True))
            s=np.linalg.svd(rect-rect.mean(0),compute_uv=False)
            residual.append(min(.04,s[1]/max(s[0],1e-8)))
        return float(np.median(residual)) if residual else 0.
    if min(map(len,sets))<8:
        return dict(k=0.,counts=list(map(len,sets)),accepted=False)
    fit=minimize_scalar(loss,args=(sets[0],),bounds=(-.25,.25),method='bounded').x
    before=loss(0,sets[1]);after=loss(fit,sets[1])
    ok=bool(after<.925*before and abs(fit)<.23)
    return dict(k=float(fit) if ok else 0.,candidate=float(fit),counts=list(map(len,sets)),
                validation_before=before,validation_after=after,accepted=ok)

def radial_grid(k,h=480,w=640):
    y,x=np.mgrid[:h,:w].astype('f')
    dx=(x-320)/320;dy=(y-240)/320
    ratio=2/(1+np.sqrt(np.maximum(.01,1-4*k*(dx*dx+dy*dy))))
    return 320+320*dx*ratio,240+320*dy*ratio

def rectify(frames,maps,is_mask=False):
    return np.stack([cv2.remap(frame,*maps,cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT) for frame in frames])

def rig_yaw_check(names,yaw):
    """Screen DA3 candidates for direction and repeatability. Never install them as calibration."""
    limits={'front':(0,3),'back':(180,22),'left_pillar':(-70,30),'right_pillar':(70,30),
            'left_repeater':(-142,30),'right_repeater':(142,30)}
    yaw=np.asarray(yaw)
    if yaw.ndim!=2 or yaw.shape[1]!=len(names):raise ValueError('Expected samples x cameras')
    report={}
    for name,values in zip(names,yaw.T):
        if len(values)<5 or not np.isfinite(values).all():
            report[str(name)]=dict(consistent=False,reason='Insufficient observations')
            continue
        ref,tol=limits[name]
        error=(values-ref+180)%360-180
        mid=float(np.median(error))
        deviation=float(np.max(abs(error-mid)))
        report[str(name)]=dict(consistent=abs(mid)<=tol and deviation<=8,
                               yaw_deg=ref+mid,max_deviation_deg=deviation)
    return report

def board_pair(left,right,square,shape=(9,6)):
    if square<=0:raise ValueError('Square size must be in metres')
    obj=np.zeros((np.prod(shape),3),np.float32)
    obj[:,:2]=np.indices(shape).transpose(2,1,0).reshape(-1,2)*square
    samples=[]; dims=None
    for file in sorted(left.glob('*.png')):
        if not (right/file.name).exists():continue
        views=[cv2.imread(str(d/file.name),0) for d in [left,right]]
        if any(v is None for v in views):continue
        if dims is None:dims=views[0].shape[::-1]
        if any(v.shape[::-1]!=dims for v in views):raise ValueError('Resolution mismatch')
        found=[cv2.findChessboardCornersSB(v,shape) for v in views]
        if all(f[0] for f in found):samples.append((obj,found[0][1],found[1][1]))
    if len(samples)<10:raise ValueError('Need at least 10 jointly visible synchronized board pairs')
    targets,aa,bb=map(list,zip(*samples))
    _,K1,d1,*_=cv2.calibrateCamera(targets,aa,dims,None,None)
    _,K2,d2,*_=cv2.calibrateCamera(targets,bb,dims,None,None)
    rms,_,_,_,_,R,t,*_=cv2.stereoCalibrate(targets,aa,bb,K1,d1,K2,d2,dims,flags=cv2.CALIB_FIX_INTRINSIC)
    return dict(K1=K1,K2=K2,D1=d1,D2=d2,R=R,t=t,size=dims,rms=rms)

def board_maps(calib,index):
    K=calib['K'+str(index)]
    return cv2.initUndistortRectifyMap(K,calib['D'+str(index)],None,K,tuple(calib['size']),cv2.CV_32FC1)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('left',type=Path)
    p.add_argument('right',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--square',type=float,required=True)
    a=p.parse_args()
    data=board_pair(a.left,a.right,a.square)
    print('Stereo reprojection RMS, pixels',data['rms'])
    np.savez(a.out,**data)
