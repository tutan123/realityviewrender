"""Paired diagnostics on uncomposited 640x368 scenes. No target-view ground truth required."""
import argparse
from html import escape
from itertools import combinations
import json
from pathlib import Path
import cv2
import numpy as np

from rvr.evaluation.check_drive import offset, metrics


def distribution(values):
    a=np.asarray(values,dtype=float)
    keep=a[np.isfinite(a)]
    out=dict(count=int(keep.size),total=int(a.size))
    if keep.size:
        out.update(median=round(float(np.median(keep)),5),p95=round(float(np.percentile(keep,95)),5))
    return out


def timing(capture,display):
    """Time pairs in seconds, one row per input. NaN display denotes a dropped frame."""
    capture=np.asarray(capture,float)
    display=np.asarray(display,float)
    if capture.ndim!=1 or capture.shape!=display.shape or not len(capture):
        raise ValueError('Expected paired capture and display timestamps')
    if (not np.isfinite(capture).all() or np.any(np.diff(capture)<=0)
            or np.isinf(display).any() or np.any(display<capture)):
        raise ValueError('Invalid clocks')
    return dict(capture_to_display_ms=distribution(1000*(display-capture)),
                dropped=int(np.isnan(display).sum()))


def pose_errors(reference,estimate):
    """Camera-to-world poses in the same metric coordinate convention. Anchor at frame 0."""
    if reference.shape!=estimate.shape or reference.ndim!=3 or reference.shape[1:]!=(4,4):
        raise ValueError('Expected two synchronized T x 4 x 4 camera trajectories')
    if not len(reference) or not np.isfinite([reference,estimate]).all():
        raise ValueError('Invalid trajectory')
    a,b=[np.linalg.inv(p[0].astype(float))@p for p in (reference,estimate)]
    rel=np.linalg.inv(a)@b
    angle=np.degrees(np.arccos(((np.trace(rel[:,:3,:3],axis1=1,axis2=2)-1)/2).clip(-1,1)))
    return dict(translation_m=distribution(np.linalg.norm(rel[:,:3,3],axis=1)),angle_deg=distribution(angle))


def detection_summary(boxes,roi):
    """Only for a preselected one-vehicle encounter. Missing detections are not GT misses."""
    first,end,x1,y1,x2,y2=roi
    if not (0<=first<end<=len(boxes) and 0<=x1<x2<=640 and 0<=y1<y2<=368):
        raise ValueError('Bad [first,end) or full-frame ROI')
    counts=[];width=[];ious=[];nested=0
    def overlap(a,b):
        inter=np.prod(np.maximum(0,np.minimum(b[2:],a[2:])-np.maximum(b[:2],a[:2])))
        return inter,np.prod(a[2:]-a[:2]),np.prod(b[2:]-b[:2])
    last=None
    for candidates in boxes[first:end]:
        selected=[np.asarray(box) for box in candidates if x1<=(box[0]+box[2])/2<x2
                  and y1<=(box[1]+box[3])/2<y2]
        counts.append(len(selected))
        # Keep the raw count. Flag a second box around part of the same object
        # separately from detections at spatially distinct positions.
        if len(selected)>1:
            pairs=(overlap(a,b) for a,b in combinations(selected,2))
            nested+=int(all(i>=.8*min(aa,bb) for i,aa,bb in pairs))
        if len(selected)!=1:
            last=None
            continue
        b=selected[0]
        width.append(b[2]-b[0])
        if last is not None:
            inter,aa,bb=overlap(last,b)
            union=aa+bb-inter
            ious.append(inter/max(1,union))
        last=b
    return dict(frames=len(counts),no_detection=counts.count(0),multiple=sum(x>1 for x in counts),
                multiple_nested=nested,
                width_px=distribution(width),consecutive_box_iou=distribution(ious),counts=counts)


class Scorers:
    def __init__(self,models=None,perceptual=False):
        self.detector=self.lp=None
        if models or perceptual:
            import torch
            self.device='cuda' if torch.cuda.is_available() else 'cpu'
            torch.set_num_threads(3)
        if models:
            from rvr.geometry.scene_features import segment_model
            self.detector=segment_model(models)
        if perceptual:
            import lpips
            self.lp=lpips.LPIPS(net='squeeze',verbose=False).to(self.device).eval()

    def neural(self,video):
        if self.detector is None and self.lp is None:return None,None
        import torch
        scores=[];boxes=[]
        with torch.inference_mode():
            x=torch.from_numpy(video[:,:,:,::-1].copy()).permute(0,3,1,2).to(self.device).float()/255
            if self.lp is not None:
                for start in range(0,len(x)-1,6):
                    t=x[start:start+7]*2-1
                    scores.extend(self.lp(t[:-1],t[1:]).flatten().cpu().tolist())
            if self.detector is not None:
                for batch in x.split(3):
                    for res in self.detector(list(batch)):
                        keep=np.isin(res['labels'].cpu().numpy(),[3,6,8])&(res['scores'].cpu().numpy()>=.5)
                        boxes.append(res['boxes'].cpu().numpy()[keep].tolist())
        return scores,boxes


def read_video(path,n):
    v=cv2.VideoCapture(str(path))
    result=np.empty((n,368,640,3),np.uint8)
    try:
        for k in range(n):
            ok,frame=v.read()
            if not ok or frame.shape!=result.shape[1:]:
                raise ValueError(f'{path} needs {n} raw 640x368 frames')
            result[k]=frame
        if v.grab():raise ValueError(f'Extra frames in {path}')
    finally:v.release()
    return result


def load_scene(folder):
    with np.load(folder/'scene.npz',allow_pickle=False) as src:
        return dict(src)


def aligned(data,reference):
    for k in ('rgb','K','target_K','c2w','target_c2w'):
        if not np.array_equal(data[k],reference[k]):
            raise ValueError(f'A/B mismatch in {k}. Lock poses, input frames and intrinsics')
    for k in ('valid','motion','warp'):
        if data[k].shape!=reference[k].shape:raise ValueError(f'Mismatched {k}')


def static_pairs(reference,support):
    """Independent flow from the first projection. Use identical static support in every arm."""
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grid=np.indices(support.shape[1:],dtype='f')[::-1].transpose(1,2,0).copy()
    prev=None
    for i,frame in enumerate(reference):
        gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
        mask=cv2.erode(support[i].astype('uint8'),np.ones((11,11),np.uint8))
        if prev is not None:
            flow=dis.calc(prev,gray,None)
            back=dis.calc(gray,prev,None)
            xy=grid+flow
            residual=flow+cv2.remap(back,xy,None,cv2.INTER_LINEAR)
            ok=(last>0)&(cv2.remap(mask.astype('f'),xy,None,cv2.INTER_LINEAR)>.999)
            ok&=np.linalg.norm(residual,axis=-1)<1.5
            yield xy,ok
        prev,last=gray,mask


def flow_l1(a,b,xy,ok):
    if not ok.any():return np.nan
    moved=cv2.remap(b,xy,None,cv2.INTER_LINEAR)
    return float(cv2.absdiff(moved,a)[ok].mean())


def transitions(values,boundaries):
    values=np.asarray(values)
    seam=np.isin(np.arange(1,len(values)+1),boundaries)
    return dict(all=distribution(values),boundary=distribution(values[seam]),interior=distribution(values[~seam]))


def evaluate(folders,scorers,roi=None,yellow=False,stem='scene_stream',poses=None,clocks=None):
    cv2.setNumThreads(3)
    ref=load_scene(folders[0])
    n=len(ref['rgb'])
    if ref['valid'].shape!=(n,368,640) or n<2:raise ValueError('Expected a 640x368 road scene')
    support=np.ones_like(ref['valid'],bool)
    rows=[];videos=[]
    for idx,folder in enumerate(folders):
        d=ref if idx==0 else load_scene(folder)
        aligned(d,ref)
        valid=d['valid'].astype(bool)
        support&=valid&~d['motion'].astype(bool)
        row=dict(scene=folder.name,frames=n,coverage_pct=round(100*float(valid.mean()),3),
                 sides_pct=[round(100*float(valid[:,88:260,s].mean()),3)
                            for s in [slice(0,100),slice(-100,None)]])
        if poses:row['pose']=pose_errors(d['target_c2w'],np.load(folder/poses,allow_pickle=False))
        if clocks:
            times=np.loadtxt(folder/clocks,delimiter=',',ndmin=2)
            if times.shape[1]!=2:raise ValueError('Expected capture_s,display_s')
            row['latency']=timing(*times.T)
        meta=folder/(stem+'.json')
        if len(folders)>1 and not meta.exists():
            raise ValueError(f'Paired evaluation needs steps and seed from {meta}')
        if meta.exists():
            info=json.loads(meta.read_text())
            if info['frames']!=n:raise ValueError('Metadata length mismatch')
            row['steps']=info['steps'];row['seed']=info['seed']
            if info.get('window_latents',5)!=5:raise ValueError('Expected five latent windows')
            seconds=info['seconds'] if 'seconds' in info else info['chunk_ready_seconds'][-1]
            row['generation_fps']=round(n/seconds,3)
            row['seconds']=seconds
            if info.get('chunk_ready_seconds'):row['first_chunk_s']=info['chunk_ready_seconds'][0]
            for k in ('gpu','peak_mib','stage_totals','variant','codec','nfe'):
                if k in info:row[k]=info[k]
            for k in ('steps','seed','variant','codec','nfe'):
                if idx and k in rows[0] and k in row and rows[0][k]!=row[k]:
                    raise ValueError(f'Use matched {k}')
        video=read_video(folder/(stem+'.mp4'),n)
        lp,boxes=scorers.neural(video)
        if lp:row['adjacent_lpips_squeeze']=transitions(lp,np.arange(17,n,20))
        if roi and boxes:row['vehicles']=detection_summary(boxes,roi)
        videos.append(video)
        rows.append(row)
    if yellow:
        # One fixed projection and common detectable rows of the timeline, never impute zero.
        vals=np.array([[offset(a[...,::-1],b) for a,b in zip(ref['warp'],vid)] for vid in videos])
        valid=np.isfinite(vals).all(axis=0)
        for row,v in zip(rows,vals):
            row['yellow_px']=metrics(np.where(valid,v,np.nan))
    errors=[[] for _ in folders];counts=[]
    for i,(xy,ok) in enumerate(static_pairs(ref['warp'],support)):
        counts.append(int(ok.sum()))
        for out,video in zip(errors,videos):
            out.append(flow_l1(video[i],video[i+1],xy,ok))
    for row,err in zip(rows,errors):
        row['static_warp_l1']=transitions(err,np.arange(17,n,20))
    return dict(reference=folders[0].name,roi=roi,static_pixels_per_pair=distribution(counts),rows=rows)


def report(result,out):
    out.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    out.with_suffix('.json').write_text(data,encoding='utf-8')
    fields=['coverage_pct','static_warp_l1.all.median','static_warp_l1.boundary.median',
            'adjacent_lpips_squeeze.all.median','yellow_px.offset_px.abs_median',
            'vehicles.no_detection','vehicles.multiple','vehicles.consecutive_box_iou.median',
            'pose.translation_m.median','latency.capture_to_display_ms.p95','generation_fps',
            'first_chunk_s','peak_mib']
    def cell(row,key):
        for part in key.split('.'):
            if part not in row:return '—'
            row=row[part]
        return f'{row:.4f}' if isinstance(row,float) else str(row)
    labels=['覆盖率 %','静态重映射误差','窗口边界误差','相邻帧 LPIPS','黄线偏差 px','未检出帧','多检出帧',
            '相邻框 IoU','位姿误差 m','延迟 P95 ms','生成 FPS','首批等待 s','显存 MiB']
    def name(scene):
        if scene.endswith('_handoff_single'):return 'V8 车尾'
        if scene.endswith('_handoff_side_single'):return 'V8 车尾与侧摄深度'
        if scene.endswith('_handoff_side_single_wide'):return 'V8 加宽历史投影'
        if scene.endswith('_handoff'):return 'V7 六路交接'
        if scene.endswith('_four'):return '四路对照'
        if scene+'_handoff' in [r['scene'] for r in result['rows']]:return '六路基线'
        return escape(scene)
    head=''.join('<th>'+name(r['scene'])+'</th>' for r in result['rows'])
    body=''.join('<tr><th>'+label+'</th>'+''.join('<td>'+cell(r,key)+'</td>' for r in result['rows'])+'</tr>'
                 for label,key in zip(labels,fields))
    html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>V7 画质对照</title><style>body{{max-width:1120px;margin:3% auto;padding:18px;color:#163d3c;font:19px/1.7 system-ui}}
    table{{border-collapse:collapse;width:100%;table-layout:fixed}}th,td{{border-bottom:1px solid #cbded6;padding:12px;text-align:left;overflow-wrap:anywhere}}
    tr:first-child{{background:#e3f3ea}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}div{{overflow:auto}}table{{min-width:660px}}</style>
    <h1>V7 画质对照</h1><p>首列场景的投影作为共同参照。静态区域取各组交集。表中误差和 IoU 取中位数。空项表示无有效观测或未启用。</p>
    <div><table><tr><th>指标</th>{head}</tr>{body}</table></div>
    <p>静态误差为光流补偿后的通道绝对差，范围 0–255。相邻帧 LPIPS 包含真实运动。车辆计数来自指定时段和区域的检测器，无法单独证明漏车。
    生成 FPS 不含上游。位姿与端到端延迟需要额外的参考轨迹和实测时间戳。</p>
    <details><summary>全部数据与样本数</summary><pre>{escape(data)}</pre></details></html>"""
    out.with_suffix('.html').write_text(html,encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stem',default='scene_stream')
    p.add_argument('--models',type=Path,help='Directory containing mask.pth, requires CUDA')
    p.add_argument('--roi',nargs=6,type=int,metavar=('FIRST','END','X1','Y1','X2','Y2'))
    p.add_argument('--lpips',action='store_true',help='Adjacent frame, includes true motion. Optional lpips package')
    p.add_argument('--yellow',action='store_true',help='Only for the public highway yellow stripe')
    p.add_argument('--poses',help='Per-folder estimated camera-to-world T x 4 x 4 NPY, metres')
    p.add_argument('--clocks',help='Per-folder capture,display CSV in seconds, no header, NaN if dropped')
    a=p.parse_args()
    if bool(a.models)!=bool(a.roi):p.error('Pass --models and --roi together')
    result=evaluate(a.folders,Scorers(a.models,a.lpips),a.roi,a.yellow,a.stem,a.poses,a.clocks)
    report(result,a.out)
    print(a.out.with_suffix('.html'))
