"""Build two self-contained readers from the project records. See README.md."""
import json
import re
from html import escape
from pathlib import Path

import markdown
from bs4 import BeautifulSoup
from media import ROOT, MEDIA, prepare, uri
from progress21 import summary as progress21

HERE = Path(__file__).resolve().parent
UPSTREAM = 'https://github.com/tutan123/realityviewrender'
DATA = json.loads((ROOT/'benchmarks/rtx3060.json').read_text(encoding='utf-8'))
ROWS = DATA['rows']


def find(group, width, codec='wan', variant='baseline', nfe=2, length=5, src='public_six'):
    matches=[r for r in ROWS if (r['group'],r['width'],r['codec'],r['variant'],r['nfe'],
                                r['window_latents'],r['source'])==(group,width,codec,variant,nfe,length,src)]
    assert len(matches)==1, (group,width,variant,nfe)
    return matches[0]


def clip(name):
    _,caption,times = MEDIA[name]
    buttons=''.join(f'<button data-cue="{t}">{t} 秒</button>' for t in times)
    duration={'v4-rolling':'31.7','v8-compare':'11.4'}.get(name,'5.7')
    aspect={'v7-handoff':'1440/838','v8-compare':'1440/768','v3-scale':'1632/604','v4-rolling':'1632/604','v5-depth':'1328/920',
            'v5-da3':'1280/736','v5-moge':'1280/736','v6-speed':'1328/918','v6-window':'1328/950'}
    return f'''<figure class="clip" style="--ar:{aspect.get(name,'1504/760')}"><video controls playsinline preload="none" aria-label="{caption}"
        poster="@@POSTER-{name}@@" src="@@VIDEO-{name}@@"></video>
        <figcaption>{caption}</figcaption><div class="cues"><span>{duration} 秒 · 10 fps</span>
        <div>{buttons}</div></div></figure>'''


def gallery():
    items=[('v5-depth','深度来源'),('v5-models','同帧对照'),('v5-hybrid-compare','边缘混合'),('v5-moge','MoGe-3 成片')]
    choices=''.join(f'<button aria-pressed="{str(i==0).lower()}">{label}</button>'
                    for i,(_,label) in enumerate(items))
    panels=''.join(clip(name) for name,_ in items)
    return '<div class="gallery"><div class="switch">'+choices+'</div>'+panels+'</div>'


def speed():
    groups=[(640,'六路 · 640 × 368'),(448,'六路 · 448 × 256'),(320,'六路 · 320 × 192'),(448,'四路 · 448 × 256')]
    bars=''
    for i,(w,label) in enumerate(groups):
        src='four' if i==3 else 'public_six'
        a=find('aligned',w,src=src)['generated_fps']
        b=find('aligned',w,'tiny','thin',src=src)['generated_fps']
        bars+=f'''<div class="plot-row"><div><strong>{label}</strong> <em>×{b/a:.2f}</em></div>
        <div><div class="track"><i style="width:{a/13*100:.2f}%"></i>{a:.2f}</div>
        <div class="track fast"><i style="width:{b/13*100:.2f}%"></i>{b:.2f}</div></div></div>'''
    return f'''<figure class="sheet plot"><h3>同一张 RTX 3060，保留两步</h3>
    <div class="key"><span>原始两步</span><span>轻量编解码 + 精简历史与参考图</span></div>
    {bars}<figcaption>单位为生成 FPS。每段 57 帧，含视频编解码和写入，模型已常驻。
    不含加载、深度、分割、投影、自车合成与显示。四路和六路取自不同道路。</figcaption></figure>'''


def flow(steps):
    return '<ol class="flow">'+''.join(f'<li><b>{name}</b><span>{desc}</span></li>'
                                      for name,desc in steps)+'</ol>'


def tasks():
    doc=BeautifulSoup((ROOT/'docs/architecture.html').read_text(encoding='utf-8'),'html.parser')
    items=doc.select('#todo details')
    assert len(items)==17
    states=['全部','已验证','检验中','待验证']
    buttons=''
    for i,state in enumerate(states):
        count=sum(i==0 or d['data-state']==state for d in items)
        buttons+=f'<button aria-pressed="{str(i==0).lower()}" data-state="{state}">{state} · {count}</button>'
    for d in items:
        for a in d.select('a'):
            a['href']='#v6' if a['href']=='#speed' else '#train'
    return '<div id="ledger"><div class="switch">'+buttons+'</div>'+''.join(str(d) for d in items)+'</div>'


def roadmap():
    work=[
        ('01','固定真实评测集','同一六路片段关闭两路做对照。加入长弯、夜间和并线，按道路分离训练与测试。','记录 60 秒连续片段的黄线漂移、车辆交接漏帧和重影次数。'),
        ('02','标定相机与修复侧向交接','验证时钟、内外参和畸变。融合车速、视觉运动和车辆三维轨迹。','检查静态点重投影误差及 P90，单独统计动态物体和侧面盲区。'),
        ('03','建立因果回放','按真实时间戳送入输入，去掉全段平滑和段尾参考，给队列设上限。','测采集到展示的 P50、P95、积压和丢帧。暂停输入后不得继续显示旧车为新观测。'),
        ('04','检验跟车一步学生','扩充不同路型和相机位姿，比较首窗、续窗和滚动误差。','同分辨率比较一步、两步和四步，在口径一致时检查质量与速度。'),
        ('05','训练短窗和更小的学生','条件只编码一次。比较 1–2 帧交付与当前长窗，按预算单独核算生成器和视觉前端。','先稳定交付每秒 5 张新图，再验证 10–20 张。同步报告首帧与 P95 延迟。'),
    ]
    return '<div class="todo">'+''.join(f'''<article><span>{n}</span><div><h3>{title}</h3><p>{action}</p>
        <p><strong>验收</strong>　{check}</p></div></article>''' for n,title,action,check in work)+'</div>'


def simulator():
    cases=[
        ('640 × 368　原始两步',find('context',640)),
        ('640 × 368　两步预览',find('aligned',640,'tiny','thin')),
        ('448 × 256　两步预览',find('aligned',448,'tiny','thin')),
        ('320 × 192　两步预览',find('short',320,'tiny','thin')),
        ('320 × 192　直接跳步',find('short',320,'tiny','thin',1)),
        ('320 × 192　两步缩至 3 组',find('short',320,'tiny','thin',2,3)),
        ('320 × 192　两步缩至 1 组',find('short',320,'tiny','thin',2,1)),
        ('320 × 192　直接跳步 + 几何减半',find('aligned',320,'tiny','thin-all',1)),
    ]
    options=''.join(f'<option {"selected" if i==3 else ""}>{name}</option>' for i,(name,_) in enumerate(cases))
    samples=json.dumps([[r['generated_fps'],r['chunk_frame_counts'],r['chunk_ready_seconds']] for _,r in cases])
    return f'''<div class="sheet sim"><h3>输入变快，第一帧能提前多少？</h3>
    <div class="choices"><select aria-label="生成配置">{options}</select>
    <div class="switch"><button data-fps="10" aria-pressed="true">10 fps</button>
    <button data-fps="24" aria-pressed="false">24 fps</button><button data-fps="30" aria-pressed="false">30 fps</button></div></div>
    <div class="readings" aria-live="polite"><div>实测生成 FPS<b></b></div><div>收集首窗<b></b></div>
    <div>首帧就绪<b></b></div><div>逐帧 P95<b></b></div></div>
    <div class="bars" aria-hidden="true"></div><div class="key"><span>等齐同窗输入</span><span>排队和计算</span></div>
    <p class="answer"></p><small>每根柱代表一帧模拟延迟，按本组最大值缩放。用一次实测的窗口耗时回放 57 帧，未计上游和显示。P95 指约 95% 的帧在该时长内就绪。</small>
    <script id="samples" type="application/json">{samples}</script></div>'''


def method_cards(table):
    cards=''
    for row in table.select('tbody tr'):
        a,b,c=[x.decode_contents() for x in row.select('td')]
        cards+=f'<article class="method"><h3>{a}</h3><p>{b}</p><p><strong>适用条件</strong>　{c}</p></article>'
    return '<div>'+cards+'</div>'


def article(markup,source_dir):
    # Format text before inserting binary assets. Keep all local source links optional.
    source=markdown.markdown(markup,extensions=['tables','fenced_code','sane_lists'])
    soup=BeautifulSoup(source,'html.parser')
    for table in soup.select('table'):
        if '方法与依据' in table.get_text():
            table.replace_with(BeautifulSoup(method_cards(table),'html.parser'))
        else:
            table.wrap(soup.new_tag('div',attrs={'class':'tablebox','tabindex':'0'}))
    for a in soup.select('a[href]'):
        if a['href'].startswith('report:'):
            a['href']=a['href'].removeprefix('report:')
            continue
        if a['href'].startswith(('https://','#')):
            continue
        if a['href']=='realtime.md':
            a['href']='#limits'
        else:
            relative=(source_dir/a['href']).resolve().relative_to(ROOT).as_posix()
            a['href']=UPSTREAM+'/blob/main/'+relative
    widgets={
        'v21summary':lambda:progress21(ROOT),
        'throughput':speed, 'depthgallery':gallery, 'ledger':tasks, 'roadmap':roadmap, 'simulation':simulator,
        'pipeline':lambda:flow([('同步','四路或六路'),('定位','车速与视觉'),('投影','深度和遮挡'),('补全','视频扩散'),('合成','虚拟车身')]),
        'training':lambda:flow([('相同输入','噪声与条件'),('冻结教师','两次去噪'),('训练学生','一次预测'),('自回放','修正漂移')]),
        'network':lambda:flow([('条件编码','每帧一次'),('历史缓存','限长更新'),('当前帧去噪','比较一步与两步'),('轻量解码','按时间交付')]),
    }
    def widget(match):
        key=match[1]
        return clip(key) if key in MEDIA else widgets[key]()
    return re.sub(r'<p>\{\{([\w-]+)\}\}</p>',widget,str(soup))


def plan():
    source=(ROOT/'docs/one_step.md').read_text(encoding='utf-8')
    source=source[source.index('## 速度和画质'):]
    source=source.replace('## 速度和画质','''## 速度和画质

**值得继续用现有权重做后训练。** 先让更小的学生学会两步教师的结果，再单独训练短窗连续生成。如果要把延迟降到 100 毫秒以内，还需要让历史条件只计算一次，移除对未来帧的依赖。

本轮在 Windows 和 RTX 3060 12 GB 上进行了 36 组测速。代码通过 31 项测试，尚未进行新权重训练或 CUDA 内核优化。原始两步仍是默认配置。下面对比同一份权重在不同设置下的结果，全部直接生成，没有插帧。

{{throughput}}

<details><summary><b>读表指南</b><span>术语</span></summary>
<p><strong>FPS</strong> 表示每秒实际生成的 RGB 帧数。播放器按 10 fps 播放，便于在同一时刻比较。</p>
<p><strong>DiT</strong> 是承担去噪的 Transformer。<strong>NFE</strong> 计每个窗口调用去噪网络的次数。直接跳步只运行两步权重的第一次预测，和训练过的一步模型有区别。</p>
<p><strong>VAE</strong> 在视频和压缩表示之间转换。压缩后的表示叫 latent。模型会把表示切成一组组 token，参与注意力计算。减少 token 能节省计算，也可能丢掉细小的车辆。</p>
<p><strong>MAE</strong> 是平均绝对差。与基线差异小只代表更像基线。<strong>FID 和 FVD</strong> 用于比较图像和视频的分布差异，同评测条件下数值越低越好。</p></details>

### 测试口径''')
    source=source.replace('### 同尺寸和同权重的对照','''{{v6-speed}}

### 同尺寸和同权重的对照''')
    source=source.replace('### 连续性和首帧','## 吞吐与首帧延迟')
    source=re.sub(r'^\[查看 320.*$', '{{simulation}}\n\n{{v6-window}}',source,flags=re.M)
    source=source.replace('## 1.3B 权重能不能继续训','## 现有权重如何蒸馏到一步')
    source=source.replace('### 第一期，最低依赖的可训练目标','### 第一期　让学生学会教师的终点\n\n{{training}}')
    source=source.replace('### 第二期，按错误类型引入训练方法','## 论文对照与技术选择')
    source=source.replace('### 需要什么数据','## 训练数据与验证集')
    source=source.replace('### 消费级实时的架构选择','## 面向消费级 GPU 的架构\n\n{{network}}')
    source=source.replace('## 本机复现','## 本机复现与训练样本导出')
    source=source.replace('[历史 317 帧测试](realtime.md)','过去的 317 帧测试')
    source=source.replace('GenOne 等','[GenOne](https://lty2226262.github.io/genone/) 等')
    note='''

### 四步模型为什么值得看

[Waypoint-2 的表 5](https://arxiv.org/pdf/2612.08135#page=9) 展示了另一条路线。去噪步骤更多时，只要每次运行的网络足够小，仍能在消费级显卡上取得高吞吐。

| 显卡 | 作者报告的 720p 含解码 FPS |
| --- | ---: |
| RTX 3060 | 11.72 |
| RTX 3070 | 16.87 |
| RTX 3090 | 28.58 |
| RTX 4090 | 59.08 |
| RTX 5090 | 74.62 |

'''
    source=source.replace('最值得复现的是',note+'最值得复现的是')
    source=source.replace('## 本机复现与训练样本导出','''### 学生模型的参数分配草案

| 组件 | 建议分配 |
| --- | ---: |
| 历史与条件编码 | 6.5 亿 |
| 当前帧去噪 | 4.0 亿 |
| 相机与几何适配 | 1.0 亿 |
| 视频编解码 | 0.5 亿 |
| 合计，未含深度和分割 | **12 亿** |

以上是待训练的设计预算。原始两步模型仍是当前默认，两份公开权重均未被修改。

## 本机复现与训练样本导出''')
    return source


def sections(is_plan):
    source_dir=ROOT/'docs' if is_plan else HERE
    if is_plan:
        markup=plan()
        index=[('speed','速度和画质'),('delay','吞吐与延迟'),('teacher','一步后训练'),('papers','论文对照'),
               ('data','训练数据'),('design','架构与预算'),('run','本机复现')]
    else:
        markup=(HERE/'history.md').read_text(encoding='utf-8')
        index=[('pipeline','生成流程'),('v1','V1　单相机'),('v2','V2　多路输入'),('v3','V3　尺度校正'),
               ('v4','V4　长片测试'),('v5','V5　深度与边角'),('v6','V6　生成提速'),
               ('v7','V7–8　旁车与一步'),('v9','V9–10　学生模型'),('v11','V11–12　作者代码'),
               ('v13','V13–14　短窗与蒸馏'),('v15','V15–16　画质基线'),
               ('v17','V17–18　新图刷新'),('v19','V19　对照复测'),
               ('v20','V20　完整窗口'),('v21','V21　首窗和历史'),('limits','当前不足'),
               ('todo','待办与验收'),('train','训练与加速')]
    blocks=re.split(r'^## ',markup,flags=re.M)[1:]
    assert len(index)==len(blocks)
    nav=body=''
    for n,((anchor,short),block) in enumerate(zip(index,blocks),1):
        title,text=block.split('\n',1)
        nav+=f'<a href="#{anchor}"><span>{n:02d}</span>{short}</a>'
        body+=f'<section id="{anchor}"><div class="overline">{n:02d} / {len(blocks):02d}</div><h2>{escape(title)}</h2>{article(text,source_dir)}</section>\n'
    return nav,body


def build(is_plan):
    nav,body=sections(is_plan)
    if is_plan:
        filename,other,more='01-realtime','../02-progress','项目全程'
        title='实时生成与一步后训练'
        headline='实时生成与<br>一步后训练'
        intro='保留完整几何条件，先降低编解码与历史计算的成本。下一步，用两步教师训练一步学生，再让短窗口只依赖已到达的画面。'
        deck='01　技术方案'
        numbers=[('2.43','FPS','640 × 368 两步预览'),('12.37','FPS','320 × 192 两步预览'),('3.31','秒','10 fps 输入模拟首帧')]
        note='前两项只计生成阶段。首帧延迟取另一轮 320 × 192 测试，尚未实现端到端实时生成。'
    else:
        filename,other,more='02-progress','archive/01-realtime','实时训练方案'
        title='项目进展与待办事项'
        headline='从行车录像到<br>车外跟车视角'
        intro='从单张照片到六路重建，再到一步生成。沿着同一辆旁车，分清几何、窗口历史和采样步数各自影响了什么。'
        deck='02　项目进展'
        numbers=[('V1–V21','','完整实验历程'),('V15','','跟车画质基线 · 两步'),('2.61','张/秒','V18 四路最新观测 · 双解码')]
        note='同一张 RTX 3060，整窗吞吐和浏览器收到新画面的速率不可混用。画质以车辆是否完整、轨迹是否连续为先。'
    shortcuts='' if is_plan else '<div class="jump21"><a href="#v21">最新 V21 ↓</a><a href="#v20">V20 对照 ↓</a><a href="11-official.html">官方导读 ↗</a></div>'
    provenance='基于' if is_plan else 'V7–V21 数据见 <a href="'+UPSTREAM+'/tree/main/benchmarks">各版本评测记录</a>。早期部分基于'
    metrics=''.join(f'<div><b>{v}<small>{u}</small></b><span>{d}</span></div>' for v,u,d in numbers)
    style=(HERE/'style.css').read_text(encoding='utf-8')
    script=(HERE/'reader.js').read_text(encoding='utf-8')
    page=f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · Reality View Render</title><style>{style}</style></head>
<body class="{filename[3:]}">
<header><div class="wrap">
<a class="wordmark" href="#top"><svg width="34" height="34" viewBox="0 0 36 36" aria-hidden="true">
<rect width="36" height="36" rx="9" fill="#0b554d"/><path fill="#ade5c4" d="M4 28 14 8h2l-5 20zm28 0L22 8h-2l5 20z"/><path stroke="#fff" stroke-width="2" d="M18 9v3m0 3v4m0 4v5"/></svg>Reality View Render</a>
<div class="actions"><a class="companion" href="{'../02-progress.html' if is_plan else '09-base.html#v21'}">{'项目全程' if is_plan else '版本对比'} ↗</a>
<button id="size" aria-pressed="false">放大文字</button><button id="print">打印</button></div>
<progress max="1" value="0" aria-label="阅读进度"></progress></div></header>
<main class="wrap" id="top">
<div class="cover"><div class="hero-copy"><div class="edition">{deck}　 /　 {'2026.12.18' if is_plan else '2026.12.20'}</div>
<h1>{headline}</h1><p>{intro}</p>{shortcuts}</div><div class="hero-image">
<img alt="公开六路录像生成的车外跟车画面" src="@@COVER@@"><span>V5　/　公开六路　·　DA3</span></div></div>
<div class="numbers">{metrics}</div><p class="context">{note}</p>
<div class="layout"><aside><nav aria-label="章节目录"><strong>阅读目录</strong>{nav}</nav></aside>
<div class="sections">{body}
<footer><h2>素材与记录</h2>
<p>{provenance} <a href="{UPSTREAM}/tree/c2e13ad">V6 代码和实测记录</a>、<a href="https://arxiv.org/abs/2611.40556">DriveRender 论文</a>与公开权重。非官方实现，结果仅用于研究和可视化。</p>
<p>早期公开样片来自 cfahlgren1 的 <a href="https://huggingface.co/datasets/cfahlgren1/tesla-fsd-drive-5min">Tesla FSD Drive 5 min</a>，按 <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a> 使用。经过同步、裁切、深度投影、生成、部分自车合成、标注和压缩。只嵌入公开衍生片段，四路实车仅列统计结果。</p>
<p>本页可单独离线阅读。引用和代码链接需联网，切换另一份报告时请将两份文件放在一起。</p>
<div class="end"><a href="{other}.html">{more} ↗</a><a href="#top">回到开头 ↑</a></div></footer></div></div></main>
<script>{script}</script></body></html>'''
    def insert(match):
        item=match[1]
        if item=='COVER':
            return uri(ROOT/'examples'/'chase.jpg')
        kind,stem=item.split('-',1)
        return uri(prepare(stem)[kind=='POSTER'])
    page=re.sub(r'@@([\w-]+)@@',insert,page)
    assert '@@' not in page and '{{' not in page
    path=(HERE.parent/'archive' if is_plan else HERE.parent)/(filename+'.html')
    path.write_bytes(page.encode('utf-8'))
    print(path.name,f'{path.stat().st_size/1e6:.2f} MB',page.count('<video'),'videos')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--progress-only',action='store_true')
    if not p.parse_args().progress_only:build(True)
    build(False)
