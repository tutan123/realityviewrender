"""Summarize V16. No road footage, latent tensors, local paths or adapter files in public output."""
import argparse
import base64
from html import escape
import json
from pathlib import Path

import cv2
import numpy as np

from rvr.media.japan_media import label,movie

CACHE=Path('tmp/v16/pairs')
ROOT=Path('output/v16')
EVAL=ROOT/'eval'
REPORT=Path('benchmarks/v16.json')
NAMES={'v14_native':'V14 原噪声','v14':'V14 同噪声','endpoint':'V16 终点','dmd':'V16 终点 + DMD'}
LABELS={'jp3525-front':'日本白天 3525','jp18277-front':'日本夜间 18277','mini0103':'nuScenes 0103','mini0916':'nuScenes 0916'}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def collect():
    train=read(ROOT/'run/train.json')
    log=train.pop('records')
    if len(log)!=train['steps_each']:raise ValueError('Incomplete training')
    train['by_epoch']=[]
    for e in range(1,train['epochs']+1):
        rows=[x for x in log if x['epoch']==e]
        if len({(r['clip'],r['window']) for r in rows})!=train['train_windows']:
            raise ValueError('Repeated or missing training windows')
        train['by_epoch'].append({k:float(np.mean([x[k] for x in rows])) for k in
                                  ('control','endpoint','aux_fit','base_flow','aux_flow','dmd_rms')})
    meta=[read(f) for f in sorted(CACHE.glob('*/*/complete.json'))]
    if (sum(m['windows'] for m in meta if m['split']=='train')!=train['train_windows']
            or {x['label'] for x in meta if x['split']=='valid'}!=set(LABELS)
            or any(m['steps']!=2 or m['adapter'] or not m['front_references'] or not m['prompt'] for m in meta)):
        raise ValueError('Invalid teacher metadata')
    teacher={x['label']:{k:x[k] for k in ('split','seed','frames','windows','seconds','peak_mib','v15_mae','v15_max')
                         if k in x} for x in meta}
    scores=read(EVAL/'scores.json')
    data=dict(teacher=teacher,features=read(Path('tmp/v16/features/features.json')),train=train,eval=scores,
              objects=read(EVAL/'objects.json'),decoder=read(EVAL/'decoder.json'))
    if (ROOT/'paced/stats.json').is_file():
        data['replay']=read(ROOT/'paced/stats.json')
        data['replay']['motion']=read(ROOT/'motion.json')
        if (ROOT/'repeat/stats.json').is_file():
            repeat=read(ROOT/'repeat/stats.json')
            for k in ('span','adapter','samples','current','retroactive'):
                if data['replay'][k]!=repeat[k]:raise ValueError('Mismatched replay')
            if any(not np.array_equal(np.load(ROOT/'paced'/f),np.load(ROOT/'repeat'/f))
                   for f in ('projection.npy','front.npy')):
                raise ValueError('Different replay inputs')
            data['repeat']=repeat
        if (ROOT/'bounded/stats.json').is_file():
            fast=read(ROOT/'bounded/stats.json')
            if fast['current']+fast['skipped_updates']!=data['replay']['current']:
                raise ValueError('Inconsistent number of candidate updates')
            idx=[r['index']//4 for r in read(ROOT/'bounded/trace.json')]
            for f in ('projection.npy','front.npy'):
                if not np.array_equal(np.load(ROOT/'bounded'/f),np.load(ROOT/'paced'/f)[idx]):
                    raise ValueError('Mismatched accepted frames')
            data['bounded']=fast
    REPORT.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    return data


def grid(items):
    for group in zip(*(x for _,x in items),strict=True):
        frames=[label(f,title) for (title,_),f in zip(items,group,strict=True)]
        yield np.vstack((np.hstack(frames[:2]),np.hstack(frames[2:])))


def paired(japan):
    for key in LABELS:
        if key.startswith('jp')!=japan:continue
        first=(Path('tmp/cross/scenes')/key/'reference.npy' if japan else CACHE/'valid'/key/'rgb.npy')
        panels=[('Real front' if japan else 'V15 / offline 2 steps',np.load(first)[::4])]
        panels.extend((title,np.load(EVAL/key/(k+'.npy'))) for k,title in
                      [('v14','V14 / matched noise'),('endpoint','V16 / endpoint'),('dmd','V16 / endpoint + DMD')])
        for i,x in enumerate(grid(panels)):
            yield label(x,f'{key}     current frame {4*i+1}')


def decoders():
    for key in LABELS:
        panels=[('V15 / Wan',np.load(CACHE/'valid'/key/'rgb.npy')[::4]),
                ('V15 / Tiny',np.load(EVAL/key/'teacher_tiny.npy')),
                ('V16 DMD / Wan',np.load(EVAL/key/'dmd_wan.npy')),
                ('V16 DMD / Tiny',np.load(EVAL/key/'dmd.npy'))]
        for i,x in enumerate(grid(panels)):
            yield label(x,f'{key}     current frame {4*i+1}')


def road():
    old=Path('output/v14/paced')
    new=ROOT/'paced'
    same=all(np.array_equal(np.load(new/f),np.load(old/f)) for f in ('front.npy','projection.npy'))
    if same:
        a,b=[[t['due'] for t in read(folder/'trace.json')] for folder in (new,old)]
        same=a==b
    panels=[('Front',np.load(new/'front.npy')),('Current projection',np.load(new/'projection.npy'))]
    if same:
        panels.append(('V14 / prior local run',np.load(old/'current.npy')))
    else:
        panels.append(('V16 / without ego overlay',np.load(new/'retrospective.npy')[::4]))
    panels.append(('V16 / endpoint + DMD',np.load(new/'current.npy')))
    yield from grid(panels)


def media(replay):
    films=[('japan','日本独立日志 · 白天和夜间',paired(True),'左上为留出实拍，右上为 V14。下排为只学终点和加入 DMD。普通前摄只用于评分。'),
           ('mini','nuScenes · 两段跟车视角',paired(False),'左上为离线 V15 教师，右上为 V14。下排为两种 V16。该机位缺少实拍真值。')]
    if replay:
        films.append(('road','四路车载回放 · 当前画面',road(),'上排是源前摄和投影。下排按画面标签对照，右下是 V16 加 DMD。车身在解码后叠加。'))
    films.append(('decoder','解码器对照 · 每行共享同一潜变量',decoders(),'上排为 V15 潜变量，下排为 V16 加 DMD 潜变量。左列用完整 Wan，右列用 Tiny。'))
    clips=[]
    for key,name,it,caption in films:
        path=ROOT/(key+'.mp4')
        def frames():
            for i,x in enumerate(it):
                if i==5 and not cv2.imwrite(str(ROOT/(key+'.jpg')),x[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,96]):
                    raise OSError('Could not save preview')
                yield x
        movie(path,frames(),2.5)
        clips.append([name,caption,base64.b64encode(path.read_bytes()).decode('ascii')])
    return clips


def table(columns,rows):
    head=''.join(f'<th scope="col">{c}</th>' for c in columns)
    body=''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)
    return f'<div class="scroller"><table class="metrics"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def player(clips):
    if not clips:
        return '<div class="note">此文件仅含数据和图表。含实拍及合成画面的本机版位于 <code>output/v16/index.html</code>。</div>'
    return """<div class="panel dark"><div class="row"><select id="film" aria-label="视频">"""+''.join(
        '<option>'+escape(c[0])+'</option>' for c in clips)+"""</select>
<button id="back">上一帧</button><button id="next">下一帧</button><output></output></div>
<video muted playsinline controls></video><div id="legend"></div>
<small>只展示每四张观测对应的最新画面。视频按 2.5 Hz 均匀播放，真实延迟和空档见下表。</small></div>
<script>
const clips="""+json.dumps(clips,ensure_ascii=False)+""";
const film=document.querySelector('#film'),v=document.querySelector('video');
function change(){let c=clips[film.selectedIndex];v.pause();document.querySelector('#legend').textContent=c[1];
v.src='data:video/mp4;base64,'+c[2];v.onloadedmetadata=()=>{v.currentTime=2.05}}
function move(n){if(!v.readyState)return;v.pause();v.currentTime=Math.max(.05,Math.min(v.duration-.1,v.currentTime+n*.4))}
v.ontimeupdate=()=>{document.querySelector('output').textContent='第 '+(1+Math.floor(v.currentTime*2.5))+' 张'}
film.onchange=change;document.querySelector('#back').onclick=()=>move(-1);document.querySelector('#next').onclick=()=>move(1);change();
</script>"""

def build(data,clips,verdict):
    t=data['train']
    s=data['eval']['summary']
    ev=data['eval']
    css=Path('reports/src/base.css').read_text(encoding='utf-8-sig')
    def number(x):return f'{x:.4f}'
    def diff(a,b):return f'{100*(a/b-1):+.2f}%'
    j=lambda k:s[k]['japan']
    delta=diff(j('dmd')['lpips'],j('endpoint')['lpips'])
    mdelta=diff(s['dmd']['mini']['lpips'],s['endpoint']['mini']['lpips'])
    html=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>V16 · 一步学生能学到多少</title><style>{css}
header .wrap{{grid-template-columns:1.2fr 1fr}}main.wrap{{max-width:1130px}}header strong{{color:var(--mint)}}
header h1{{font-size:clamp(36px,4vw,58px)}}.bar .wrap{{gap:6px}}.bar a{{letter-spacing:0}}header .note{{background:#193b41;border-color:var(--mint)}}
@media(max-width:850px){{header .wrap{{display:block}}}}@media(max-width:490px){{.bar a{{font-size:11px}}}}</style></head>
<body><nav class="bar"><div class="wrap"><a href="#home">V16 / 10</a><a href="#compare">对照</a><a href="#score">画质</a>
<a href="#speed">刷新</a><a href="#training">训练</a><a href="#todo">待办</a><button onclick="document.body.classList.toggle('large')">字号</button></div></nav>
<header id="home"><div class="wrap"><div><div class="eyebrow">DRIVERENDER　/　RTX 3060　/　320 × 192</div>
<h1>一步学生<em>能学到多少？</em></h1><p>固定 V15 两步教师，从同一份 V14 短窗口权重出发。两组各更新 {t['steps_each']} 次，唯一的损失差异是分布匹配蒸馏 DMD。</p>
<div class="row"><span class="badge">每次 1 个潜帧</span><span class="badge">11 条训练场景</span><span class="badge">4 条留出场景</span></div></div>
<div class="note"><strong>单独看 DMD 的作用</strong><p>对照只学终点的学生，日本实拍 LPIPS 变化 {delta}，nuScenes 对教师的 LPIPS 变化 {mdelta}。负数表示更接近相应参照。小样本单次训练，尚不能推断总体收益。</p></div></div></header>
<main class="wrap"><section id="compare"><div class="eyebrow">01　/　同一观测时刻</div><h2>只看此时能交付的画面</h2>
<p>旧 V14、只学终点的 V16、额外加入 DMD 的 V16 使用同一份投影和初始噪声。对照 V14 时沿用 V14-still 的权重，统一切换成教师的 CPU 噪声序列。每次只传到当前时刻的输入前缀，评测仅取解码结果的最后一张。</p>"""
    html+=player(clips)
    html+=f'<div class="note">{escape(verdict)}</div></section>'
    html+='<section id="score"><div class="eyebrow">02　/　画质</div><h2>实拍保真与教师拟合分开评分</h2>'
    html+='<p>日本 3525 白天与 18277 夜间各有 37 组观测，留出普通前摄，使用宽前摄和其他五路。每段评估 10 张当前画面，按行程等权平均。第二列种子实验只改初始噪声。LPIPS、MAE 与变化误差都越低越好。</p>'
    def row(label,x,seed):
        return [label,number(x['lpips']),seed,*[f"{x[k]:.2f}" for k in ('mae','corners','delta','reset_delta')]]
    html+=table(['前摄对实拍','LPIPS','换种子 LPIPS','MAE','上角','相邻变化','跨窗变化'],
                [row('V15 离线教师',ev['teacher_japan'],'未测')]+
                [row(name,j(k),number(s[k]['second_seed']['lpips'])) for k,name in NAMES.items()])
    html+='<p>上角各取顶端三分之一、两侧四分之一。相邻变化衡量连续两张当前画面的变化与实拍变化差多少。跨窗只计相隔五个潜帧窗口的交接，即第 17 张到 21 张，随后每 20 张再取一次。小样本对异常帧敏感。</p>'
    rows=[]
    for key,name in LABELS.items():
        jp=key.startswith('jp')
        r=ev['scenes'][key]
        metric='vs_truth' if jp else 'vs_teacher'
        rows.append([name,'真实前摄' if jp else 'V15 教师',r['count'],
                    *[number(r['arms'][k][metric]['lpips']) for k in NAMES]])
    html+=table(['逐场景 LPIPS','参照','当前画面',*NAMES.values()],rows)
    html+='<p>V14 原噪声按旧协议用 CUDA 逐次抽取。V14 同噪声仅把随机噪声改为 V15 的 CPU 生成和每窗口重复规则，后者用于训练效果对照。两组使用相同的 V14-still 适配器。</p>'
    html+='<h3>车辆检测与边缘位置</h3>'
    checks=[]
    for key,name in [('teacher','V15 教师'),('v14','V14 同噪声'),('endpoint','V16 终点'),('dmd','V16 终点 + DMD')]:
        entries=[site[key] for site in data['objects'].values()]
        checks.append([name,*[sum(x['boxes'][m] for x in entries) for m in ('real','matched','missing','extra')],
                       number(np.mean([x['edge']['f1'] for x in entries]))])
    html+=table(['日本 20 张当前画面','实拍检出','同时匹配','未匹配实拍框','额外框','边缘 F1 ↑'],checks)
    html+='<p>同一 Mask R-CNN 在实拍和生成画面中检测汽车、摩托车、巴士、卡车，置信度至少 0.5、框面积至少 64 像素。每帧以 IoU ≥ 0.5 一一匹配，不区分车辆子类。重复出现的同一辆车会重复计数。未匹配可能来自检测器，不能当作真实车辆漏检率或跨镜头身份指标。Canny 边缘容忍一像素偏移，按两段等权平均 F1。</p>'
    html+='<p>nuScenes 的两个跟车机位没有实拍真值。每段 117 组观测、30 次当前更新。对教师的距离衡量复现能力，无法证明几何真实或没有旁车残影。四段未参与本轮参数更新，但旧版本评估中已经看过。</p>'
    html+=table(['nuScenes 对教师','LPIPS','MAE','上角','相邻变化','跨窗变化'],
                [[name,number(s[k]['mini']['lpips']),*[f"{s[k]['mini'][m]:.2f}" for m in ('mae','corners','delta','reset_delta')]] for k,name in NAMES.items()])
    html+='<h3>模糊来自解码器吗？</h3><p>重新运行 V16 DMD，先核对 Tiny 的输出与上次评分图逐像素相等，再让完整 Wan 解码相同潜变量。另一组对教师终点做反向替换。下面比较当前画面的 LPIPS，越低越接近参照。</p>'
    decode=data['decoder']
    html+=table(['比较对象','V15 + Wan','V15 + Tiny','V16 + Wan','V16 + Tiny'],
        [[label,*[number(decode[key][m]['lpips']) for m in ('teacher_wan','teacher_tiny','dmd_wan','dmd_tiny')]]
         for key,label in [('jp','日本对实拍'),('mini','nuScenes 对 V15 + Wan')]])
    html+='<p>nuScenes 用教师原图作参照，因此 V15 + Wan 与自身的距离是零。两行的参照不同，数值不能直接合并。此次只检查相同潜变量换解码器的影响，没有把计算耗时计入学生测速。</p>'
    html+='</section><section id="speed"><div class="eyebrow">03　/　延迟</div><h2>一步推理的实际刷新率</h2>'
    html+=table(['预投影模型路径','新画面数','顺序处理能力','P50','P95','峰值分配'],
                [[name,r['current'],f"{r['hz']:.2f} 张/秒",f"{r['p50_ms']:.1f} ms",f"{r['p95_ms']:.1f} ms",f"{r['peak_mib']/1024:.2f} GiB"] for k,name in NAMES.items() for r in [s[k]]])
    html+='<p>计时包含短窗口组装、轻量编码、一次网络求值与解码，已预热。排除上游几何和浏览器。首张单独输出，之后每四张观测只更新一次。即便模型处理能力更高，10 Hz 输入下也只能稳定交付约 2.5 Hz 的新观测。</p>'
    if 'replay' in data:
        r=data['replay']
        if 'repeat' in data:
            html+='<h3>重复播放同一段录像</h3><p>首测的模型耗时在中途突增。处理完旧帧才接下一帧的方式使延迟积压。单独复测时没有并发运行本项目的其他实验。两次的前摄及投影逐像素一致。</p>'
            html+=table(['四路到浏览器','当前 Hz','观测 P50','观测 P95','模型 P95','排队 P95','超 400 ms'],[
                [title,f"{s['hz']:.2f}",*[f"{s['durations_ms'][k][n]:.0f} ms" for k,n in
                [('total','p50'),('total','p95'),('model','p95'),('queue','p95')]],s['over_400ms']]
                for title,s in [('首测',r),('单独复测',data['repeat'])]+([('过期跳过',data['bounded'])] if 'bounded' in data else [])])
            if 'bounded' in data:
                b=data['bounded']
                html+=f"<p>第三次保留首尾，在几何投影后跳过已晚于计划 {b['max_age_ms']} 毫秒的模型请求。实际交付 {b['current']} 张，跳过 {b['skipped_updates']} 次，最长回执间隔 {b['longest_delivery_gap_ms']/1000:.2f} 秒。只统计交付帧的延迟，未交付的观测仍更新几何。单次试验受系统负载影响，不能把所有差异归于这项开关。</p>"
            html+='<p>下面保留首测的详细分解。模型阶段峰值约 1.66 秒，随后排队峰值达 11.57 秒。一次浏览器回执最长约 36 毫秒。没有定位到最初降速的硬件原因，V17 要优先限制队列中观测的年龄。</p>'
        html+=f"""<h3>车载四路录像到本机浏览器</h3>
<p>V16 加 DMD 使用平面投影与车速积分，实际处理 {r['samples']} 组观测，时间跨度 {r['span']:.1f} 秒。浏览器收到 {r['current']} 张当前画面。另有 {r['retroactive']} 张回顾帧不计入刷新，源录像有 {r['gaps']} 处空档。</p>
<div class="cards"><div><small>当前画面刷新率</small><div class="num">{r['hz']:.2f} Hz</div></div>
<div><small>到浏览器回执 P50</small><div class="num">{r['durations_ms']['total']['p50']:.0f} ms</div></div>
<div><small>到浏览器回执 P95</small><div class="num">{r['durations_ms']['total']['p95']:.0f} ms</div></div></div>"""
        html+=table(['阶段','P50 · ms','P95 · ms','最大 · ms'],[
            [title,*[f"{r['durations_ms'][k][q]:.1f}" for q in ('p50','p95','max')]]
            for k,title in [('queue','队列'),('decode','解码与缩放'),('projection','平面投影'),('model','模型'),('compose','合成与 JPEG'),('browser','传输与回执'),('total','观测到回执')]])
        html+=f"<p>浏览器两次绘制回调，计时器回退 {r['timers']} 次。回放排除索引、设备曝光、显示器扫描与远程桌面。四路路径未运行 Pi3X 或完整分割，不能用作六路高质量方案的延迟。</p>"
        html+=table(['回放时段','匹配角点 / 候选','帧间位移偏差中位','P90'],[
            [f"{m['start']:.0f}–{m['end']:.0f} 秒",f"{m['matched']} / {m['corners']}",f"{m['median_px']:.2f} px",f"{m['p90_px']:.2f} px"] for m in r['motion']])
        html+='<p>比较共同可见角点的二维运动，只能识别局部不一致。投影和生成同时滑动可能逃过检测。这里没有持续一分钟的真实位姿误差。</p>'
    html+='</section>'

    html+=f"""<section id="training"><div class="eyebrow">04　/　后训练</div><h2>哪些参数真正更新了</h2>
<div class="flow">
<div class="step"><span>01　/　教师</span><b>V15 全窗两步</b><p>1.3B 公开底座、完整 Wan、黑车提示和每窗首尾源参考。日本投影采用 Pi3X、雷达、分割和历史。nuScenes 使用已有的六路投影。</p></div>
<div class="step"><span>02　/　学生</span><b>V14 短窗一步</b><p>保留轻量编解码、折叠空提示、稀疏条件、固定历史噪声。单独编码此刻投影，参考只用 t−4 和 t。缓存冻结主干输出。</p></div>
<div class="step"><span>03　/　损失</span><b>同一个终点，两个损失</b><p>对照组回归教师潜变量。另一组额外使用 {t['weight']} 倍 DMD 代理损失。每组只训练末层 LoRA 和读出，共 {t['student_parameters']:,} 个参数。</p></div></div>
<p>离线打分时把五个单独预测的潜帧放回同一窗口，再用教师原来的文本、历史、点云和参考条件估计去噪方向。先把学生样本加噪到 5/6，用冻结两步模型提供速度基准，用 {t['aux_parameters']:,} 参数的辅助线性残差拟合学生分布。另抽新噪声，比较两者预测的终点，归一化后作为学生更新方向。辅助打分器不会部署到推理过程。</p>
<div class="note warn">这是单噪声级、单窗口、共享冻结特征的 DMD 代理实验。公开的两步权重代替了不可得的完整打分教师。每个学生预测只读到当前观测，离线教师标签可以含未来信息。输入因果性只从预制投影之后验证。</div>
<p>训练共 {t['train_windows']} 个窗口、{t['unique_latents']} 个潜帧，{t['epochs']} 轮。每组 {t['steps_each']} 次更新，辅助网络 {t['aux_steps']} 次更新。训练主循环 {t['seconds']:.1f} 秒，峰值分配 {t['peak_mib']/1024:.2f} GiB。教师生成和特征提取单独执行。速度误差比较使用同一批新抽样噪声，不能替代画质评估。</p>"""
    html+=table(['轮次','仅终点 MSE','DMD 组终点 MSE','原速度 MSE','辅助速度 MSE','更新方向 RMS'],
                [[i,*[number(r[k]) for k in ('control','endpoint','base_flow','aux_flow','dmd_rms')]]
                 for i,r in enumerate(t['by_epoch'],1)])
    html+='</section><section id="todo"><div class="eyebrow">05　/　待办</div><h2>下一轮先验证什么</h2>'
    html+=table(['优先级','下一项','判断依据'],[
        ('P0','定位四路回放的长停顿','同机交替运行 V14 与 V16，分段记录编解码、主干与同步耗时，核对交付率和最长间隔。'),
        ('P0','复核端点与 DMD 的稳定性','多次独立训练、更长行程与更多旁车交接。分开评估外观和运动。'),
        ('P0','保住边缘和车辆身份','标注遮挡、再次出现和重复车形。比较轻量解码与完整 Wan。'),
        ('P1','V17 提高更新频率','对比每帧因果预测与观测重投影。分开统计生成、重投影与重复帧。'),
        ('P1','连续轨迹与延迟','带真实位姿的多条 60 秒记录。记录世界坐标漂移与观测到画布的 P95。')])
    html+='</section><footer>V16 · 仅用于研究和回放，生成画面可能包含虚构内容。<a href="#home">返回顶部 ↑</a></footer></main></body></html>'
    if not clips and ('data:video/' in html or '<video' in html):raise ValueError('Media in public edition')
    dest=ROOT/'index.html' if clips else Path('reports/archive/10-v16.html')
    dest.write_text(html,encoding='utf8',newline='\n')
    print(dest,dest.stat().st_size)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collect',action='store_true')
    p.add_argument('--private',action='store_true')
    a=p.parse_args()
    cv2.setNumThreads(1)
    d=collect() if a.collect else read(REPORT)
    note=Path('docs/versions/V16.md').read_text(encoding='utf-8-sig').splitlines()[2].strip()
    build(d,[],note)
    if a.private:build(d,media('replay' in d),note)
