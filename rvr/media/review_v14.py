"""Generate shareable numeric V14 results or a private local video review."""
import argparse
import json
from pathlib import Path

ROOT=Path('output/v14')


def read(path):
    return json.loads((ROOT/path).read_text())


def numbers():
    paced=read('paced/stats.json')
    trace=read('paced/trace.json')
    if len(trace)!=paced['current'] or 4*len(trace)-3!=paced['samples']:
        raise ValueError('Incomplete benchmark')
    return dict(replay=paced,ages_ms=[round(r['total']*1000,2) for r in trace],
                relative_s=[round(r['due'],4) for r in trace],
                short=read('short/scores.json'),short_train=read('short/train.json'),
                still=read('still/scores.json'),still_train=read('still/train.json'),
                matched_short=read('short/matched/scores.json'),
                matched_still=read('still/matched/scores.json'),
                teachers=read('teachers.json'),guard=read('guards/scores.json'))


def screen_review(frames):
    """Render each current RGB once at its measured browser ACK time."""
    import base64
    import subprocess
    import numpy as np
    import cv2
    trace=read('paced/trace.json')
    stamps=np.array([r['due']+r['total'] for r in trace])
    pts=np.rint((stamps-stamps[0])*1000).astype(int)
    if len(frames)!=len(pts) or np.any(np.diff(pts)<=0):
        raise ValueError('Need increasing browser timestamps')
    # Bound parser recursion even for multi-minute captures.
    parts=[f'eq(N\\,{i})*{ms}' for i,ms in enumerate(pts)]
    while len(parts)>1:
        parts=['('+'+'.join(parts[i:i+8])+')' for i in range(0,len(parts),8)]
    expr=parts[0]
    out=ROOT/'chase.mp4'
    h,w=frames.shape[1:3]
    subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
                    '-s',f'{w}x{h}','-framerate','2.5','-i','pipe:0','-an',
                    '-vf','settb=1/1000,setpts='+expr,'-enc_time_base','1:1000',
                    '-fps_mode','vfr','-vcodec','libx264','-pix_fmt','yuv420p',
                    '-crf','16','-movflags','+faststart',str(out)],
                   input=frames.tobytes(),check=True)
    check=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_frames','-show_entries','frame=pts_time','-of','json',str(out)]))
    np.testing.assert_allclose([float(f['pts_time']) for f in check['frames']],pts/1000,
                               rtol=0,atol=.001)
    data=base64.b64encode(out.read_bytes()).decode()
    still=base64.b64encode(cv2.imencode('.jpg',frames[len(frames)//2,:,:,::-1])[1]).decode()
    return (f'<figure><video controls muted playsinline loop preload="none" '
            f'poster="data:image/jpeg;base64,{still}" src="data:video/mp4;base64,{data}"></video>'
            '<figcaption>跟车视角 · 按浏览器逐帧回执时间重建，含源录像间断。'
            '从首张画面开始，图像取自 JPEG 压缩前，车身为模拟绘制。</figcaption></figure>')


def videos():
    import numpy as np
    from rvr.media.review_v12 import clip
    def frames(k):return np.load(ROOT/(k+'.npy'))
    cols=[frames('paced/'+k) for k in ('front','projection','current')]
    current=clip(ROOT,'current',np.concatenate(cols,axis=2),
        '左为前摄，中为四路平面投影，右为浏览器接收的当前画面（JPEG 编码前）。按 2.5 帧/秒等间隔导出，压缩了两处源录像空档。',2.5)
    guards=[]
    for key in ['local-proxy','passing-full','dawn-all']:
        guards.append(np.concatenate([np.load(f'output/v12/next/{key}.npy'),
                                      frames('guards/'+key)],axis=2))
    compare=clip(ROOT,'guard',np.concatenate(guards),
        '左为 V12 两步，右为同一输出加保护。依次是四路高速、六路旁车、晨间四路。第一段左侧车尾含估算几何。')
    short=[]
    for name in ['0103','0916']:
        short.append(np.concatenate([frames(branch+'/'+name+'-'+arm)[::4]
                    for branch,arm in [('short','short'),('still','untrained'),('still','short')]],2))
    variants=clip(ROOT,'students',np.concatenate(short),
        '从左到右为回灌历史的短窗、固定历史噪声的 V10、固定历史噪声后训练的短窗。仅看每次最新画面。',2.5)
    return screen_review(cols[2])+current,compare,variants


def report(data,media):
    s=data['replay']
    timings=s['durations_ms']
    current,guard,variants=media
    x=data['relative_s']
    y=data['ages_ms']
    scale=max(400,max(y))
    pts=' '.join(f'{a*820/x[-1]:.2f},{150-144*b/scale:.2f}' for a,b in zip(x,y))
    latency=''.join(f'<tr><td>{name}</td><td>{timings[key]["p50"]:.1f}</td>'
                    f'<td>{timings[key]["p95"]:.1f}</td><td>{timings[key]["max"]:.1f}</td></tr>'
                    for name,key in [('排队','queue'),('四路读取与解码','decode'),('投影','projection'),
                                     ('模型与编解码','model'),('合成与 JPEG','compose'),
                                     ('传输至画布确认','browser'),('端到端','total')])
    def mean(kind,arm,metric):
        values=list(data[kind][arm].values())
        return sum(r[metric] for r in values)/len(values)
    arms=''.join(f'<tr><td>{title}</td><td>{mean("matched_"+kind,arm,"latent_mse"):.4f}</td>'
                 f'<td>{mean("matched_"+kind,arm,"current_mae"):.2f}</td>'
                 f'<td>{mean(kind,arm,"current_mae"):.2f}</td></tr>'
                 for title,kind,arm in [('回灌 · V10 原参数','short','untrained'),
                    ('回灌 · 训练后','short','short'),('独立投影 · V10 原参数','still','untrained'),
                    ('独立投影 · 训练后','still','short')])
    warning='本机私有回放，包含真实录像，请勿外传。' if current else '公开版仅含数值。视频和推理权重留在本机。'
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>V14 · 从四路录像到浏览器</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#101921;color:#e8f1ef;font:18px/1.7 system-ui,"Microsoft YaHei",sans-serif}}
main{{max-width:1040px;margin:auto;padding:4vw}}h1{{font-size:clamp(32px,5vw,56px);line-height:1.18}}
h2{{margin-top:2em;font-size:26px}}small,figcaption,footer{{color:#b4c6d0;font-size:16px}}b,small{{color:#88e8c6}}
section{{display:flex;flex-wrap:wrap;gap:12px}}section div{{background:#1c2c37;padding:18px;flex:1;min-width:155px;border-radius:12px}}
strong{{display:block;font:600 30px/1.35 system-ui;color:#92ebcf}}figure{{margin:1.2em 0}}
video,svg,table{{width:100%;background:#172630;border-radius:10px}}table{{border-collapse:collapse;font-size:clamp(14px,2.4vw,18px);font-variant-numeric:tabular-nums}}
td,th{{text-align:right;padding:9px;border-bottom:1px solid #334854}}td:first-child,th:first-child{{text-align:left}}tr:last-child{{color:#93eacf}}
</style><main><small>REALITY VIEW　/　V14　 ·　RTX 3060 12 GB　 ·　320 × 192</small>
<h1>每秒能看到几张新画面？</h1>
<p>{warning} 这次用四路行车录像模拟输入，模型预热后，按原始帧号推进到本机浏览器。</p>
<section><div>源时间跨度<strong>{s['span']:.1f} 秒</strong></div><div>当前画面<strong>{s['current']} 张</strong></div>
<div>实际更新<strong>{s['hz']:.2f} Hz</strong></div><div>延迟 P95<strong>{timings['total']['p95']:.0f} ms</strong></div></section>
{current}
<p>共处理 {s['samples']} 组同步观测。每四个新输入更新一次，另外 {s['retroactive']} 张回顾帧在生成时已经过时，未送到直播画布。两处相机空档中最长 {s['largest_gap_ms']/1000:.2f} 秒。时间跨度包含空档，模型没有重启。</p>
<h2>延迟有没有持续增加？</h2>
<figure><svg viewBox="0 0 820 156" role="img" aria-label="逐次延迟，从零至 {scale:.0f} 毫秒">
<path d="M0 6H820 M0 78H820 M0 150H820" fill="none" stroke="#48606c" stroke-dasharray="5 5"/>
<polyline points="{pts}" stroke="#82e6c2" stroke-width="2.6" fill="none"/></svg>
<figcaption>横轴 0 至 {s['span']:.0f} 秒，纵轴 0 至 {scale:.0f} 毫秒。前后 10 秒中位数分别为 {s['first_10s']['p50']:.0f} 和 {s['last_10s']['p50']:.0f} 毫秒。排队没有明显累积。延迟与空间漂移要分开判断。</figcaption></figure>
<table><tr><th>阶段 / 毫秒</th><th>中位数</th><th>P95</th><th>最长</th></tr>{latency}</table>
<p>从计划到达时间测到 JPEG 解码、画布绘制和浏览器回执。双帧回调超时 {s['timers']} 次。解码与投影统计全部输入，其余统计当前画面。各列分位数不能直接相加。未计入相机曝光、冷启动、预读索引和显示器扫描。</p>
<h2>短窗口做了什么改动？</h2>
<p>每次只预测一个潜帧。固定初始噪声、独立编码当前投影，仍用上一时刻和当前前摄、过去位姿与解码缓存。相比连续回灌生成结果，这种做法缓解了大片色块。转弯处仍会出现护栏扭曲，遮挡时可能漏掉车辆。</p>
{variants}
<table><tr><th>nuScenes 均值</th><th>配对潜变量 MSE</th><th>配对 MAE</th><th>常规 MAE</th></tr>{arms}</table>
<p>旧两步结果作参照。配对测试逐元素核对了与教师相同的噪声。常规测试使用相同种子，单潜帧的噪声排列与五潜帧教师不同。两条路线已用于挑选方案，后续还要独立盲测。</p>
<h2>边角颜色和旁车交接</h2>
{guard}
<p>仅在已有可靠投影的区域修正纹理，运动物体仅取当前帧内部。在两侧空白区削弱缺少依据的高色差。该处理单独用 V12 对照，未计入上面的延迟。可见区更贴合投影，无法由此证明车辆身份连续，也不能推断盲区中一定有车。</p>
<h2>教师与 DMD</h2>
<p>两步官方混合版加前摄参考及局部校正，作为新视角的感知质量候选。旧两步保留作潜变量标签。V13 的小规模 DMD 试验与本页短窗为两项独立实验，尚未合并训练。当前回放仅使用车速积分和平面投影，未运行深度和分割网络。</p>
<footer>本机研究原型。车身为模拟绘制，画面包含生成内容，不可用于驾驶判断。</footer></main></html>"""


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--private',action='store_true')
    args=p.parse_args()
    results=numbers()
    (ROOT/'summary.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    (ROOT/'numbers.html').write_text(report(results,('','','')),encoding='utf8')
    if args.private:
        (ROOT/'review.html').write_text(report(results,videos()),encoding='utf8')
