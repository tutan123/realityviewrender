"""Build the public study and a self-contained private edition with local RGB and video."""
import argparse
import base64
from html import escape
import json
from pathlib import Path

from base_notes import CHAPTERS as ORIGINAL
from latest_pair import CHAPTER,latest
from update18 import results
from pair18 import versus
from trial19 import evidence
import chain_audit as audit
CHAPTERS=[*ORIGINAL,CHAPTER]

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
B=ROOT/'benchmarks'
V=ROOT/'output/v15'
N=ROOT/'output/base15'
UP='https://github.com/XUjiayi777/DriveRender/blob/1179cbdd0229e3dc89946d66f1fa25508086a627/'
OUR='https://github.com/tutan123/realityviewrender/blob/main/'
MENU=audit.MENU+[('versus','首看　官方 × V18'),('route19','试验　V19 画质与速度'),('measured19','实测　PSR 与长停顿'),
      ('current18','回顾　V17 / V18'),('now','00　V16 / DMD'),('start','01　先看结论'),('compare','02　同帧对照'),('input','03　一帧的旅程'),('matrix','04　逐项对齐表'),
      ('time','05　窗口与计算量'),('clarity','06　清晰度实验'),('depth','07　深度与旁车'),('speed','08　速度和漂移'),
      ('plan','09　下一步决策'),('links','10　源码与复现')]


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def safe(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')


def section(key,title):
    return f'<section id="{key}"><div class="eyebrow">{dict(MENU)[key]}</div><h2>{title}</h2>'


def note(s,warn=False):
    return '<div class="note'+(' warn' if warn else '')+'">'+s+'</div>'


def table(headers,rows,cls='detail',highlight=()):
    head=''.join(f'<th scope="col">{x}</th>' for x in headers)
    body=[]
    for i,row in enumerate(rows):
        if len(row)!=len(headers):raise ValueError(row)
        tag=' class="highlight"' if i in highlight else ''
        body.append('<tr'+tag+'>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>')
    return f'<div class="scroller" tabindex="0"><table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def links(sources,checkout):
    out=[]
    for name,rel,target in sources:
        official=rel.startswith(('driverender/','realityview/'))
        if not official:rel=audit.local_source(rel).relative_to(ROOT).as_posix()
        url=(UP if official else OUR)+rel
        file=(checkout if official else ROOT)/rel
        lines=file.read_text(encoding='utf-8-sig').splitlines()
        line=next((i for i,x in enumerate(lines,1) if target in x),None)
        if not line:raise ValueError((rel,target))
        url+='#L'+str(line)
        out.append(f'<a href="{url}" target="_blank" rel="noopener">{"官方" if official else "项目"} · {name} ↗</a>')
    return '<div class="sources">'+''.join(out)+'</div>'


def matrix(checkout):
    n=sum(len(x[3]) for x in CHAPTERS)
    html=section('matrix',f'把两套实现拆成 {n} 个问题')
    html+='<h3>先看三项一致性检查</h3>'
    html+=table(['检查位置','怎样对照','实际结果','结论的边界'],[
        ('几何投影','复用相同的逐时刻 Pi3X 深度、激光雷达、相机和网格，与作者 Projector.project 分别投影。','台场、品川、涩谷各自跟车第一帧的 RGB、有效和动态掩码逐像素相同。','只测第一帧。没有覆盖多帧历史、其他数据集适配器或换精度的深度网络。'),
        ('生成入口','旧 V15 在作者 PandaSet 001 样例上对照原生 generate 与本地灵活窗口封装。','原生 832 × 480 共 29 帧，逐通道最大差为 0，包含短尾窗。','是相同条件的数值复核。样例缺少跟车实拍真值。'),
        ('参考图隔离','核查留出测试中每张源图像素、内参、位姿和深度输入序号。','5 条日志 × 37 时刻，每组使用宽前摄与其余五路，普通前摄单独评分。','宽前摄和目标前摄视野高度重叠，留出视角可能比车外机位容易。')])
    html+=note('作者原生路径走 <code>driverender.rollout.generate</code>。本地只要缩到 320 × 192 或加了额外参考，就改走灵活窗口封装。两条路径共用上游模型，表中的“对齐”指明对应的模块，不能推及完整官方运行环境。')
    html+='<p>每组先读作者路径，再看项目改了什么。最后一列解释影响或验证办法。来源按钮指向相应实现。</p><div class="row" style="margin:18px 0"><button id="expand">展开全部</button>'
    for key,title,*_ in CHAPTERS:
        html+=f'<button data-open="group{key}">{key} {title.split("、")[0]}</button>'
    html+='</div>'
    for key,title,intro,rows,refs in CHAPTERS:
        opened=' open' if key=='01' else ''
        html+=f'<details id="group{key}"{opened}><summary>{key}　{title}</summary><p>{intro}</p>'
        html+=table(['观察项','作者 Base','本项目的对应实现','影响与验证'],rows)+links(refs,checkout)+'</details>'
    return html+'</section>'


def camera_svg():
    return """<svg class="diagram" viewBox="0 0 680 322" role="img" aria-label="旧相机与官方跟车相机的离地高度、退后距离和俯视角">
<rect width="680" height="322" rx="14" fill="#102e37"/>
<defs><pattern id="grid" width="35" height="35" patternUnits="userSpaceOnUse"><path d="M35 0H0V35" fill="none" stroke="#30505a" stroke-width="1"/></pattern></defs>
<rect x="20" y="22" width="640" height="254" fill="url(#grid)"/>
<path d="M20 274H660" stroke="#8ca5aa" stroke-width="2"/>
<path d="M124 61L540 273L124 274Z" fill="#58e6bd" opacity=".09"/>
<g fill="none" stroke-width="2"><path d="M124 61L540 273" stroke="#7deac8"/><path d="M40 138L530 274" stroke="#ffbf85"/><path stroke-dasharray="5 6" stroke="#73959b" d="M124 274V61H328 M40 274V138H198 M390 274V60"/></g>
<g fill="#7deac8"><circle cx="124" cy="61" r="8"/><path d="M165 61A41 41 0 0 1 160 80L124 61Z" opacity=".5"/></g>
<circle cx="40" cy="138" r="8" fill="#ffbf85"/>
<path d="M312 249Q312 240 335 239L353 220H413L438 238L464 243Q476 246 476 261H312Z" fill="#d5eae5"/><path d="M344 238L358 224H384V238ZM390 224H411L432 238H390Z" fill="#173741"/>
<g fill="#0b2229" stroke="#c7dbd6" stroke-width="3"><circle cx="344" cy="262" r="13"/><circle cx="444" cy="262" r="13"/></g>
<g font-family="Segoe UI,Microsoft YaHei,sans-serif" font-size="18" font-weight="600">
<text fill="#7deac8" x="140" y="47">官方 follow　高 6.1 m · 后退 7.6 m · 27°</text>
<text fill="#ffbf85" x="53" y="125">旧机位　高 3.9 m · 后退 10 m · 15.5°</text>
<text fill="#bdd3d5" x="30" y="303" font-size="16">侧视示意 · 同一地面原点</text><text fill="#bdd3d5" x="514" y="303">行车方向 →</text></g></svg>"""


def uri(data,kind):
    return 'data:'+kind+';base64,'+base64.b64encode(data).decode('ascii')


def frame(file,idx=19):
    import cv2
    import numpy as np
    if file.suffix=='.npz':
        with np.load(file) as f:im=f['warp'][idx]
    else:im=np.load(file,mmap_mode='r')[idx]
    ok,x=cv2.imencode('.jpg',im[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,97])
    if not ok:raise ValueError(file)
    return uri(x.tobytes(),'image/jpeg')


def actual():
    tag='jp15367'
    p=ROOT/'output/jp14/steps_probe'/tag
    cases={
      'v10':('V10 · 一步',p/'v10.npy'),
      'decode':('V10 · 只换解码器',p/'v10_decoder.npy'),
      'dense':('V10 · 完整条件',p/'v10_dense.npy'),
      'bad':('V10 · 强行两步',p/'v10_two.npy'),
      'dmd':('V13 · 一步 DMD',p/'dmd.npy'),
      'old':('旧投影 · 上游空提示',V/tag/'empty_base_two.npy'),
      'base':('旧投影 · 固定提示两步',V/tag/'fixed_base_two.npy'),
      'one':('旧投影 · 原权重一步',V/tag/'fixed_base_one.npy'),
      'refs':('旧投影 · 两步加参考',V/tag/'fixed_base_refs.npy'),
      'lidar':('跟车 · V15 雷达插值',V/'geometry-fixed'/tag/'follow.npy'),
      'stream':('跟车 · Pi3X 流式几何',N/'small/stream'/tag/'follow.npy'),
      'seg':('跟车 · 加分割',N/'small/seg'/tag/'follow.npy'),
      'hist':('跟车 · 分割和历史',N/'small/seg_history'/tag/'follow.npy'),
      'withref':('跟车 · 历史和参考',N/'small/seg_history_refs'/tag/'follow.npy')}
    photos={k:[frame(f,i) for i in (0,19,36)] for k,(_,f) in cases.items()}
    def options(default):
        return ''.join(f'<option value="{k}"'+(' selected' if k==default else '')+f'>{text}</option>' for k,(text,_) in cases.items())
    presets=[('base v10','看原始差距'),('decode v10','只改解码'),('base one','只改步数'),('base old','只改提示'),
             ('lidar stream','雷达与 Pi3X'),('stream seg','只加分割'),('seg hist','再补历史'),('hist withref','再加参考')]
    html='<div class="panel dark"><div class="row">'+''.join(f'<button data-ab="{value}">{title}</button>' for value,title in presets)+'</div>'
    html+=f"""<div class="row" style="margin:13px 0"><select id="left" aria-label="左侧方案">{options("base")}</select><button id="swap">左右互换</button>
<select id="right" aria-label="右侧方案">{options("v10")}</select>
<select id="shot" aria-label="查看台场帧"><option>第 1 帧</option><option selected>第 20 帧</option><option>第 37 帧</option></select></div>
<div class="split pairlabel"><span id="leftname"></span><span id="rightname"></span></div>
<div class="comparebox" id="pair"><img class="left" alt="左图"><img class="right" alt="右图"><i></i><input aria-label="滑动分割线" type="range" min="0" max="100" value="50"></div>
<small>拖动分割线，或聚焦后按方向键。画面来自 320 × 192 的同一场景，放大便于看差异。旧投影与新跟车机位不同，判断单个因素时优先使用预设。</small>
<script type="application/json" id="photos">{safe(photos)}</script></div>"""
    a=frame(V/'geometry-empty-native'/tag/'follow.npy')
    b=frame(V/'geometry'/tag/'follow.npy')
    html+=f"""<h3>回到你最初看到的那一帧</h3><div class="panel dark"><div class="split pairlabel"><span>左　原图 empty20 · 空提示</span><span>右　固定黑车提示</span></div>
<div class="comparebox native"><img src="{a}" alt="原生空提示"><img src="{b}" alt="原生固定提示"><i></i><input aria-label="原图与黑车提示的分割线" type="range" min="0" max="100" value="50"></div>
<small>同一台场第 20 帧、同一雷达插值投影和车身、种子 72367，均为原生两步。左上蓝色树影、左下多出的黑色轮廓在两边都可以找到。黑车本来就在投影里。</small></div>"""
    a=frame(N/'native/stream'/tag/'follow.npy')
    b=frame(N/'native/seg_history'/tag/'follow.npy')
    html+=f"""<h3>换到作者跟车机位，观察画面边缘</h3><div class="panel dark"><div class="split pairlabel"><span>左　Pi3X 当前点云</span><span>右　分割与十帧历史</span></div>
<div class="comparebox native"><img src="{a}" alt="流式投影"><img src="{b}" alt="加入分割、历史"><i></i><input aria-label="原生画面分割线" type="range" min="0" max="100" value="50"></div>
<small>原生 832 × 480，台场第 20 帧。两边均为全尺寸 Wan、作者固定提示和两步权重。右侧同时改变分割和历史，独立影响见上方小图预设。</small></div>"""
    clips={}
    for label,path,caption in [
      ('原生机位与历史',N/'native.mp4','上排为 Pi3X 原始投影和 V15 雷达插值生成结果。下排为 Pi3X 流式几何和分割加历史生成结果。四格均为同一个跟车机位。'),
      ('台场、品川、涩谷',N/'conditions.mp4','上排依次为流式几何、增加分割、分割加历史。下排为 V15 雷达插值、流式加参考、分割历史加参考。每 37 帧切一条路线。'),
      ('学生强行两步',V/'steps.mp4','上排 V10，下排 V13。三列依次为一步、直接两步、学生第一步加原版第二步。'),
      ('源前摄留出',V/'front.mp4','左上为实拍，第一排后两列为 V10 和仅换完整解码器。第二排是原版两步、强行一步、两步加前摄参考。')]:
        clips[label]=[uri(path.read_bytes(),'video/mp4'),caption]
    choices=''.join(f'<option>{s}</option>' for s in clips)
    return html+f"""<h3>连续播放，别只看一帧</h3><div class="panel dark"><div class="row"><select id="film" aria-label="切换对比视频">{choices}</select><button data-delta="-1">上一帧</button><button data-delta="1">下一帧</button><button data-delta="0">第 20 帧</button><output id="frame"></output></div><video controls muted playsinline preload="metadata"></video><div id="legend" class="muted"></div><small>内嵌视频均以 10 FPS 回放。片内时间与生成耗时分开统计。</small><script type="application/json" id="clips">{safe(clips)}</script></div>"""


def header(private,short=False):
    title='DriveRender · 官方、V15、V18 与 V20 全链路对照'
    css=(HERE/'base.css').read_text(encoding='utf-8-sig')
    css+='\n'+(HERE/'audit.css').read_text(encoding='utf8')
    desc='本地影像版' if private else '公开数据版'
    scene=camera_svg()
    caption='两套跟车视角。相机抬高后，原先被遮住的地面也要生成。'
    if private:
        image=uri((ROOT/'output/audit/jp1341-21.png').read_bytes(),'image/png')
        scene=f'<img class="heroimg" src="{image}" alt="品川第 21 帧，官方组件与 V15 保留银白色旁车轮廓，V18 中几乎消失">'
        caption='品川第 21 帧　·　左起为官方组件、V15 加参考、V18'
    toc=''.join(f'<a href="#{k}">{t}</a>' for k,t in (audit.MENU if short else MENU))
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{css}</style></head><body>
<nav class="bar"><div class="wrap"><a href="#top">DriveRender　/　{"13" if short else "09"}</a><span>技术笔记　·　{desc}</span>
<div class="row"><button id="font">大字阅读</button><button id="print">打印 / PDF</button></div><i id="progress"></i></div></nav>
<header id="top"><div class="wrap"><div><div class="eyebrow">REALITY VIEW　 /　 1179cbd　 /　技术链路复核</div>
<h1>同一辆旁车，<br><em>为什么消失了？</em></h1>
<p>从右后摄像头追到屏幕。逐项核对官方、V15 与 V18 的投影、网络结构、参数、训练和调度，V20 分别检验激光补点、历史、条件采样、编解码与一步蒸馏。</p>
<div class="row"><span class="badge">RTX 3060</span><span class="badge">官方两步 × V18 一步</span><a class="badge" style="background:#7deac8;color:#0c292f" href="{'#v20-closed' if private else '11-official.html#watch-v20-closed'}">看 V20 效果视频 ▶</a><a class="badge" href="#v20">V20 最新实验 ↓</a><a class="badge" href="#flowaudit">逐项对照 ↓</a><a class="badge" href="#fullclip">三列视频 ↓</a><a class="badge" href="#cause">查看原始相机 ↓</a></div></div>
<figure>{scene}<figcaption>{caption}</figcaption></figure></div></header>
<div class="wrap layout"><aside aria-label="目录"><div class="eyebrow">阅读目录</div>{toc}<small>可离线阅读<br>点源码链接时才需联网</small></aside><main>"""


def intro(private):
    html=section('start','先拆开三个容易混在一起的变化')
    html+="""<p>你当时看到的 <code>empty20.jpg</code> 已经是 832 × 480 的原生计算，走完整 Wan 编解码和两步生成，换成了作者跟车姿态并加入车身网格。那张图用的还是空提示。斑马线和车尾已经变清楚，说明黑车提示解释不了当时的全部变化。</p>
<div class="cards"><div><small>观察条件 · 原生对小图</small><div class="num">6.5 倍</div>832 × 480 包含的像素数是 320 × 192 的 6.5 倍。机位还改变了斑马线占多少像素。</div>
<div><small>相同潜变量 · 换回 Wan 解码</small><div class="num">−6.6%</div>V10 的前摄 LPIPS 从 0.2546 降到 0.2379。解码器本身就影响细纹理。</div>
<div><small>相同原版权重 · 一步恢复两步</small><div class="num">−19.0%</div>前摄像素误差从 28.89 降到 23.39。感知误差只降约 1.1%，不同指标衡量不同现象。</div></div>"""
    html+=note('<strong>我的判断</strong>　原生画面有更多像素，完整解码器能还原更多纹理，作者两步权重也更适合自己的采样时间表。还有机位、投影覆盖、参考、随机噪声和学生训练的差别。没有一个实验能把这些影响相加，算出每项解释了原截图的百分之几。')
    html+='<h3>先记住这四个名字</h3>'
    html+=table(['文中简称','固定了什么','与作者的差异','适合回答的问题'],[
        ('作者 Base','公开 RealityView 1.3B 两步、完整 Wan、固定提示、无额外参考。','以仓库 1179cbd 为准。离线预处理和流式重建各有配置。','代码实际做了什么？'),
        ('V15 对齐版','直接复用作者模型和调度，保留画质。','旧日本投影或 V15 雷达插值，另有 320 × 192 缩图、参考图实验。','哪项改动造成差距？'),
        ('本轮 Pi3X','日本六路接作者流式深度和投影，保留两步。','日本适配、Windows 精度与算子、分段缓存。额外分割、历史和参考分别开关。','换空间输入能改善哪里？'),
        ('V10 / V13','一步学生、轻量编解码、稀疏条件、空提示。','V10 有监督拟合，V13 另做 DMD 小规模实验。V14 再改短窗。','要提速，哪些模块值得保留？')])
    html+='<p>以下将同一设置内只改一项的结果称为“对照”。跨版本和不同机位的结果用来观察现象。带实拍真值的数字来自留出前摄，跟车视角只作定性观察。</p></section>'
    html+=section('compare','你可以如何判断哪幅画真的更好')
    html+='<p>先看横向白线是否连续，再看树枝能否和天空分开。最后播放连续帧，找路沿的重影是否跟着物体移动，以及保险杠是否忽明忽暗。锐利的假边缘也会显得清楚。</p>'
    if private:
        html+=actual()
    else:
        html+=note('公开页保留全部数字、图解和交互计算。原始行程及衍生影像留在本机。运行第 10 节的生成命令后，打开 <code>output/base15/study.html</code> 即可切换 14 种方案、拖动分割线并逐帧播放 4 段内嵌对照。')
    html+=table(['推荐顺序','固定项','改动项','应该看哪里'],[
        ('先看细节','V10 完全相同的输出潜变量。','只换解码器。','路面细纹、白线边缘。两图车位不应大幅改变。'),
        ('再看两步','原版 1.3B、种子、固定提示、旧投影。','采样一次或两次。','色块、天空亮度、车尾轮廓。第 18 帧起，之前生成的历史也会产生影响。'),
        ('再看几何','新机位、固定提示、两步、相同输入组。','雷达插值与 Pi3X 两套重建。','上角树木、左下路沿、车身遮挡。这里还同时改变了掩码、历史和曝光策略。'),
        ('最后看旁车','Pi3X、相同相机、相同种子。','先加分割，再增历史，最后加参考。','停放车辆是否被抹去，动态物体是否留下第二道轮廓。')])
    return html+'</section>'


def pipeline():
    steps=[('相机组帧','找到同一时刻的六张 RGB。用各自快门的位姿处理时差。'),
           ('深度与尺度','Pi3X 估计每个像素离相机多远，激光点帮助修正米制深度。'),
           ('投影到目标相机','用深度决定遮挡，输出颜色、是否有效、是否可能移动。合成自车和阴影。'),
           ('打包条件','Wan 压缩投影。射线描述视点，掩码暗示哪里有实测，文本描述场景。'),
           ('两步去噪','从噪声开始，用同一组条件预测两次更新方向。生成结果的一部分传给下一窗。'),
           ('还原与展示','Wan 或轻量解码器将潜变量变回视频。生成一段与立刻显示当前画面是两个指标。')]
    html=section('input','从摄像头到一条斑马线')
    html+='<div class="flow">'+''.join(f'<div class="step"><span>0{i}</span><b>{k}</b><p>{v}</p></div>' for i,(k,v) in enumerate(steps,1))+'</div>'
    html+="""<h3>一条白线如何跑到车后视角</h3>
<p>用像素坐标 <code>p = (u,v,1)</code> 示意。相机内参 K 描述焦距和主点。用 K 的逆将像素变成方向，再乘相机坐标系的深度 Z，得到白线上的三维点。外参把它从源相机搬到世界，再搬到目标相机。</p>
<pre>相机点　P = Z · K源⁻¹ · p
目标点　Q = T目标到世界⁻¹ · T源到世界 · [P, 1]
新像素　q = K目标 · Q前三项 / Q深度</pre>
<p>同一条射线上有树叶和远景时，深度估错会把树叶投到天空。举一个平移近似，焦距 488 像素、横向基线 2 米，真实深度 10 米被估成 12 米，投影位置约差 16.3 像素。这个量级足以产生双边。示例只说明灵敏度。</p>"""
    html+='<figure class="panel">'+camera_svg()+'<figcaption>角度是相对水平向下的俯视角。图中虚线表示高度和水平参考，车辆为示意。抬高相机会暴露真实摄像头从未看到的遮挡区。</figcaption></figure>'
    html+="""<h3>看懂“条件”这个词</h3>
<p>投影图给颜色和大体位置，掩码告诉网络哪些区域有观测。相机射线规定看向哪里。历史潜帧提供先前生成的外观。可选的前摄参考给另一视角的纹理。即使输入投影完整，扩散模型仍会重新合成像素，不能保证每一块都原样复制。</p>
<p>作者实际使用的英文提示如下。黑车的几何位置另由网格提供。</p>
<pre lang="en">A photorealistic shot of a black sedan driving along a road. The camera moves smoothly while the car and surroundings remain visually consistent.</pre></section>"""
    return html

def windows():
    html=section('time','第 20 帧究竟用了多少信息')
    html+="""<p>一次前向会处理一组压缩后的画面。这里把压缩时间轴上的一格称为潜帧。橙色是所选画面，浅绿是同一潜帧内的其他画面。</p>
<div class="panel dark"><div class="control"><label for="frameNo">选择第几张</label>
<input type="range" id="frameNo" min="1" max="37" value="20"><output id="frameValue"></output></div>
<div class="timegrid" id="timeline"></div><div id="explain" aria-live="polite"></div></div>
<p>第 20 张在第二窗。第一组覆盖第 18 至 21 张，使用第 21 张的相机。整窗要用第 18 至 37 张。即使两步缩到一步，只要整窗输入还依赖未来，当前画面仍然要等。这里按每 100 毫秒收到一组相机计算。</p>
<h3>同样叫“历史”，到底保存了什么</h3>"""
    html+=table(['位置','保留什么','本轮处理'],[
        ('几何侧','可用的静态世界点。用于补被挡住的缺口。','流式基准关闭。扩展最多回看 10 帧，优先当前像素。'),
        ('扩散侧','上窗最后 3 个生成潜帧。防止外观突然改变。','首窗用噪声初始化，续窗保留图像信息并把历史相机填零。'),
        ('编解码侧','Wan 时域卷积需要的前序特征。','跨窗口传递缓存，让续窗按每 4 张一组连续工作。')])
    html+="""<h3>为什么原生尺寸明显更慢</h3>
<p>先经 VAE 空间压缩 8 倍，再按 2 × 2 的潜空间块进入 DiT。每个块成为一个 token，即网络一次处理的一个位置。下面切换网格与参考帧，查看一个完整窗口的规模。</p>
<div class="panel"><div class="row"><select id="resolution" aria-label="生成分辨率"><option value="small">320 × 192</option><option value="native">832 × 480</option></select>
<select id="layout" aria-label="条件组合"><option value="base">Base · 无参考</option><option value="reference">完整 · 两张参考</option><option value="still">V16 / 1 latent</option><option value="thin">V10 · 棋盘抽样</option></select></div>
<div class="cards"><div><small>单个潜帧的空间位置</small><output id="spaces"></output></div><div><small>单窗总 token</small><output id="tokens"></output></div>
<div><small>每头全自注意力位置对数 N²</small><output id="attention"></output></div></div>
<small>完整序列由 5 组目标、5 组投影、3 组历史和 0 或 2 组参考构成。V10 和 V16 对历史和两组参考各保留一半。V16 一次只预测 1 个潜帧，实际只验证了小图。N² 是标准稠密层的位置对计数，最后一层、融合算子、文本与编解码耗时另计。</small></div>
<p>同样条件下，分辨率让空间位置变为 6.5 倍，稠密注意力的位置对变为 42.25 倍。显存和实际时间还取决于实现。因此不能用这个倍率直接换算帧率。</p>
<h3>两步到底在做什么</h3>
<pre>起点 z₀ 为随机噪声
时间表 σ(u) = 5u / (1 + 4u)　　u 取 1、0.5、0
第 1 次　z₁ = z₀ + (5/6 − 1) × vθ(z₀, 1, 条件)
第 2 次　z₂ = z₁ + (0 − 5/6) × vθ(z₁, 5/6, 条件)</pre>
<p>网络 vθ 预测潜变量的更新方向。第二次看到了已经更新的 z₁，能够根据中途状态重新估计方向。V10、V13 的学生只学从起点预测终点。硬加第二次调用，就要求它在未充分监督的中间状态作答。</p></section>"""
    return html


def clarity(d):
    m=read(B/'v15.json')['mean']
    def variants(keys):
        rows=[]
        for name,key in keys:
            a=m[key]
            f=a['front']
            rows.append([name,f"{f['lpips']:.4f}",*[f"{f[k]:.2f}" for k in ('mae','corners','boundary')],
                         f"{a['fps']:.2f}" if 'fps' in a else '未计时'])
        return table(['路径','LPIPS ↓','MAE ↓','上角 ↓','跨窗 ↓','生成 FPS ↑'],rows,'metrics')
    html=section('clarity','把“看着清楚”换成可以复核的实验')
    html+='<p>三段各 37 帧，普通前摄留出，宽前摄参与六路重建。以下均为 320 × 192 旧投影。表中每个分数先在一条行程内取平均，再对三条行程等权平均。计时含生成器编解码，排除预先重建和写文件。</p>'
    html+=note('<strong>读数方法</strong>　LPIPS 用视觉网络特征比较外观，越低越接近实拍。MAE 是 RGB 通道绝对差的平均值，范围 0 至 255。上角选两个上方角落，各宽 1/4、高 1/3。跨窗只看第 17 到 18 帧的变化与实拍变化相差多少。')
    html+='<h3>实验 A　只在原版权重上调步数、提示与参考</h3>'
    gap=d['prompt_change']
    html+=f"<p>回到你看到的原生台场跟车图。使用同一雷达投影，只切换空提示和固定提示，第 20 帧两张结果的 RGB 平均绝对差是 {gap['frame20']:.2f}，全 37 帧为 {gap['mean']:.2f}，满量程 255。这衡量两次输出之间的变化。要问哪次更接近真实画面，请看下方有真值的小图实验。</p>"
    html+=variants([('空提示 · 一步','empty_base_one'),('空提示 · 两步','empty_base_two'),('固定提示 · 一步','fixed_base_one'),
                    ('固定提示 · 两步','fixed_base_two'),('固定提示 · 两步加参考','fixed_base_refs')])
    html+='<p>固定提示下，两步对整体色彩和上角的帮助大于对 LPIPS 的帮助。涩谷夜间 LPIPS 甚至从 0.1987 上升至 0.2250。只把空提示换成固定提示，两步均值从 0.2513 降至 0.2405。再加入参考降至 0.2129。计时受当次负载影响，提示切换的速度不能用单次结果解释。</p>'
    html+='<h3>实验 B　保留学生，逐项恢复计算</h3>'
    html+=variants([('V9 · 一步 Wan','v9'),('V10 · 一步','v10'),('V10 · 只换解码','v10_decoder'),('V10 · 换编解码','v10_wan'),
                    ('V10 · 恢复稠密条件','v10_dense'),('V10 · 直接两步','v10_two'),('V10 后接原版第二步','v10_mix'),
                    ('V13 · 一步 DMD','dmd'),('V13 · 直接两步','dmd_two'),('V13 后接原版第二步','dmd_mix')])
    html+='<p><strong>解码器是值得优先优化的部件。</strong> V10 用完全相同的潜变量换 Wan 解码，LPIPS 改善约 6.6%。只换解码没有完整链路计时。换编解码两端时，生成速度从 23.25 降至 9.29 FPS。稠密条件恢复后是 20.46 FPS，提示可以先按区域保留需要的参考细节。</p>'
    html+='<p>V9 的一步已有 0.2263，优于旧投影上的原版固定提示两步。两者训练和条件不同。直接给 V10 加第二步反而到 0.4024。DMD 在 V13 的小试验只把一步 LPIPS 从 0.2546 降至 0.2534。后训练是否有效，取决于教师、条件和监督方式。</p>'
    html+='<h3>实验 C　把原生分辨率也固定住</h3>'
    native=read(B/'japan-v14.json')['native']['summary']
    keys=[('上游组件 · 空提示两步','official2'),('上游组件 · 加参考','refs'),('轻量两步','fast2'),
          ('V10 一步','v10'),('V10 加细节保护','v10_plus'),('V13 一步','dmd')]
    html+=table(['品川 · 832 × 480','前摄 LPIPS ↓','MAE ↓','生成 FPS ↑'],[
        [label,f"{native[k]['full']['lpips']:.4f}",f"{native[k]['full']['mae']:.2f}",f"{native[k]['fps']:.2f}"] for label,k in keys],'metrics')
    html+='<p>旧品川实验在同一原生尺寸仍能看到原版权重和 V10 的差距。V10 的细节保护可改善前摄指标，是否损伤跟车画面的遮挡关系还要单独看。此处只有一条行程，不能同上面三段均值直接相减。</p>'
    html+='<h3>实验 D　多出来的细线有多少真的对得上</h3>'
    e=d['edge']
    keys=[('V10','v10'),('V10 只换解码','v10_decoder'),('原版固定提示一步','fixed_base_one'),('原版固定提示两步','fixed_base_two'),
          ('原版两步加参考','fixed_base_refs'),('V15 雷达插值','lidar'),('Pi3X 当前','stream'),('分割、历史、参考','seg_history_refs')]
    html+=table(['三段共 111 帧','边缘数量比','精确率 ↑','召回率 ↑','F1 ↑'],
                [[name,*[f"{100*e[k]['all'][i]:.1f}%" for i in ('density','precision','recall','f1')]] for name,k in keys],'metrics')
    html+='<p>对灰度图用 Canny 的 60 和 150 阈值检测边缘，使用 L2 梯度。以相邻 3 × 3 范围容忍一个像素偏移。数量比为生成边缘数除以实拍边缘数。精确率看生成的边有多少贴近实拍，召回率看实拍的边有多少被找回，F1 为两者的调和平均。按全部边缘计数汇总。</p>'
    html+=note('V15 固定提示两步的边缘比 V10 多，精确率却更低。仅换解码也没有明显提高 F1。这说明观感、特征相似和边缘位置是不同问题。该检测会受到曝光和对比度影响，也不能识别车辆身份。',True)
    return html+'</section>'

LABEL={'lidar':'V15 雷达插值','stream':'Pi3X 当前','seg':'加分割','seg_history':'分割和历史',
       'stream_refs':'当前加参考','seg_history_refs':'分割、历史、参考'}
SITES={'15367':'台场转弯','1341':'品川直行','2144':'涩谷夜间'}


def depth(d,hold,private):
    html=section('depth','Pi3X 和分割究竟帮在哪里')
    html+='<p>把问题分成两层。第一层用激光雷达检查几何距离。第二层看模型生成的画面能否还原一台未参与输入的真实相机。两套实验的前摄使用规则不同。</p><h3>第一层　预测深度是否接近留出的激光点</h3>'
    records=d['depth']['frames']
    models=d['depth']['models']
    n=sum(r['held'] for r in records)
    total=sum(r['available'] for r in records)
    html+=f'<p>三条路线各取下标 1、12、19、32 的四个时刻。这一步允许模型看普通前摄。投影激光点，排除标注动态区域及其边缘，按 16 × 16 网格轮流留出约五分之一的区域。在 {total:,} 个候选中，三种方法共同有效的 {n:,} 个点用来打分。拟合尺度和局部校正时都不使用这些点的真值。</p>'
    html+='<p>AbsRel 是预测深度与实测深度之差的绝对值除以实测深度，按有效点加权。第一列先按全局中位数缩放，后面再用同一局部逆深度拟合。Pi3X 输入六路原图与标定，DA3 读六路缩图，MoGe 使用单前摄、1,200 个 token 和 3 轮细化。结果包含输入条件的差异。</p>'
    rows=[]
    for key,name in [('da3','DA3-Large'),('moge','MoGe-3 ViT-L'),('pi3x','Pi3X')]:
        row=[name,f"{100*models[key]['scaled']:.2f}%",f"{100*models[key]['knn']:.2f}%"]
        for site in SITES:
            cases=[r for r in records if r['case'].startswith(site+'-')]
            score=sum(r['held']*r[key]['knn'] for r in cases)/sum(r['held'] for r in cases)
            row.append(f'{100*score:.2f}%')
        rows.append(row)
    html+=table(['方案','全局缩放 ↓','局部校正 ↓','台场 · 局部','品川 · 局部','涩谷 · 局部'],rows,'metrics',(2,))
    html+='<p>Pi3X 的优势主要来自台场。品川的 MoGe 局部结果略低，涩谷三者非常接近。激光点集中在能反射的表面，细树枝、天空与反光玻璃往往缺测。这个测试无法给这些区域背书，也没有在三种深度模型上都跑完整生成。</p>'
    html+='<h3>第二层　投影条件如何改变最终画面</h3>'
    html+='<p>每次留出普通前摄，用宽前摄补齐六路。目标相机的真实标定和姿态用于指定生成视角，普通前摄像素只在评分时读取。每段 37 帧、每段固定种子、320 × 192，完整 Wan、固定提示、两步 Euler。扩展保留作者核心，改变输入条件。</p>'
    html+=table(['简称','深度 / 几何','动态与补洞','源参考'],[
        ('V15 雷达插值','旧 V15 雷达补稠密，带曝光平滑。','三维框标注与 10 帧历史。','关闭'),
        ('Pi3X 当前','作者逐时刻六路与激光校正。','外部运动掩码关闭，无补洞。','关闭'),
        ('加分割','同上。','增加 Mask R-CNN，无历史。','关闭'),
        ('分割和历史','同上。','保留分割，最多 10 帧静态点补洞。','关闭'),
        ('当前加参考','同 Pi3X 当前。','不加外部分割与历史补洞。','每窗源相机首尾各一张。'),
        ('分割、历史、参考','同 Pi3X 当前。','分割与 10 帧静态点补洞。','每窗源相机首尾各一张。')])
    a=d['arms']
    scores=[[label,a[key]['mean']] for key,label in LABEL.items()]
    options=[('lpips','LPIPS'),('mae','全图像素误差'),('upper_left','左上误差'),('lower_left','左下误差'),('corners','双上角误差'),('box','物体框内误差'),('delta','相邻帧变化误差'),('boundary','跨窗变化误差')]
    opts=''.join(f'<option value="{key}">{label}</option>' for key,label in options)
    html+=f"""<div class="panel"><div class="split"><strong>留出前摄 · 越短越好</strong><select id="metric" aria-label="评价指标">{opts}</select></div><div id="bars" class="chart"></div>
<small>横轴从零开始，以当前指标的最高值为上限。换指标后请读右侧数值。</small>
<script type="application/json" id="scores">{safe(scores)}</script></div>"""
    html+=table(['生成方案','台场','品川','涩谷','LPIPS 均值 ↓','MAE ↓','生成 FPS'],[
        [label,*[f"{a[key]['sites'][s]['front']['metrics']['lpips']:.4f}" for s in SITES],
         f"{a[key]['mean']['lpips']:.4f}",f"{a[key]['mean']['mae']:.2f}",f"{a[key]['mean']['fps']:.2f}"] for key,label in LABEL.items()],'metrics',(5,))
    html+=note('<strong>最重要的对照是“分割和历史”到“分割、历史、参考”。</strong> 只加两张输入参考，三段前摄平均 LPIPS 从 0.2286 降至 0.1950，约下降 14.7%。相对没有任何扩展的 Pi3X 当前路径降约 19.0%。但台场单段最低的是当前加参考。')
    html+=table(['生成方案','左上 ↓','左下 ↓','物体框 ↓','相邻变化 ↓','跨窗 ↓','台场跟车覆盖 ↑'],[
        [label,*[f"{a[key]['mean'][i]:.2f}" for i in ('upper_left','lower_left','box','delta','boundary')],
         f"{100*a[key]['sites']['15367']['follow']['projection']['filled']:.1f}%"] for key,label in LABEL.items()],'metrics',(5,))
    html+='<p>左上和左下各取宽 1/4、高 1/3。物体框是三维标注投影的粗区域，按像素数合并，包含邻近背景。相邻变化比较相邻帧差与实拍帧差。覆盖率统计 832 × 480 投影在车身合成前的非空比例，最后一列才对应台场跟车画面。其他列都来自留出前摄。</p>'
    html+='<h3>把原生第 20 帧分区，看看扩散之前就缺了多少观测</h3>'
    regions=d['visible_regions']
    if private:
        p=ROOT/'tmp/base15/scenes'
        x=frame(p/'stream/follow/jp15367/scene.npz')
        y=frame(p/'seg_history/follow/jp15367/scene.npz')
        html+=f"""<div class="panel dark"><div class="split pairlabel"><span>左　Pi3X 当前投影</span><span>右　加分割和静态历史</span></div>
<div class="comparebox native"><img src="{x}" alt="当前点云"><img src="{y}" alt="历史补洞后的点云"><i></i><input aria-label="投影覆盖变化" type="range" min="0" max="100" value="50"></div>
<small>这是扩散前的 RGB 条件。黑色可能是缺测，也可能来自车身或阴影，下面用有效掩码计数。</small></div>"""
    keys=['tree','curb','fence','bumper']
    html+=table(['跟车机位 · 有效覆盖','左上树木','左下路沿','右上围栏','车尾附近'],[
        [LABEL[k],*[f"{100*row[j]['frame20']:.1f}%" for j in keys]] for k,row in regions['measurements'].items()],'metrics')
    html+='<p>取车身合成后的有效掩码，区域坐标按左上角为原点，右下边界不包含在内。依次为 '+ '、'.join(str(regions['rectangles'][k]) for k in keys)+'，每组为 [左, 上, 右, 下]。这里统计的是条件支持，车身网格也算有效。区域与前摄评分不同。</p>'
    html+=note('旧投影的左上覆盖更高，仍有大片蓝色。Pi3X 当前画面里蓝影明显缩小，后保险杠下方的重复轮廓减轻，左下路沿仍有黑线。加历史后，树旁多出红蓝色块，右上围栏上方也有弯折。历史能填洞，也可能引入错误颜色。这些观察限于台场第 20 帧。')
    html+='<h3>从局部缺陷倒推应该改哪一层</h3>'
    html+=table(['症状','实测线索','目前能解释什么','下一项验证'],[
        ('左上树木拉伸','只切到 Pi3X 当前，左上误差从 25.54 变为 26.11。再叠加分割、历史和参考到 22.52。','稀疏树枝与远景容易错层，高机位可见范围也不同。单纯降低深度均值不能保证改善。','把投影的有效率、深度断边和源相机编号叠在同一位置，区分错投和生成补全。'),
        ('左下路沿重影','左下误差 19.71 → 17.16 → 15.81。台场当前投影覆盖 52.4%，分割加历史后约 65.2%。','更多观测有助于近地面。历史旧点可能在转弯时落错位置。','按时间和重投影一致性限制历史，路沿看双边数量和移动方向。'),
        ('旁车交接','仅加分割，物体框内误差 30.00 → 28.17。历史再降至 28.14。','可能移动的类别从静态拟合中排除，框内像素更接近实拍。逐帧掩码不能判断跨镜头是否为同一辆车。','用实例 ID 和遮挡标注量化重复车、丢失、交接时间和旧轮廓寿命。'),
        ('后保险杠','原生空提示与固定提示都有异常。前摄真值里没有跟车自车。','车身网格、地面、阴影与扩散重绘都可能影响车尾。','保存深度测试前后和网格边缘的遮挡图，逐像素核查，再决定是否保护车身几何。')])
    html+=note('本轮确实运行了 TorchVision Mask R-CNN ResNet-50 FPN V2。使用 COCO 类别 1、2、3、4、6、7、8，实例分数和像素概率阈值均为 0.5。它是 GMOS-S 的替代实验。还没验证运动速度、跨镜头身份和真正的残影持续帧数。',True)
    html+='<h3>额外验证　两条此前未用于本项目对比的录制日志</h3>'
    html+='<p>固定前面选好的配置，另外取 3525 白天、18277 夜间，各从下标 80 连取 37 组。录制日志与前三段和另外两段旧回放均不同。只做留出普通前摄测试，不计入上方均值。</p>'
    keys=['stream','stream_refs','seg_history','seg_history_refs']
    html+=table(['独立行程 · LPIPS ↓',*[LABEL[x] for x in keys]],
        [[label,*[f"{hold[site]['scores'][k]['lpips']:.4f}" for k in keys]] for site,label in [('3525','白天 3525'),('18277','夜间 18277')]],'metrics')
    change=[]
    for site,label in [('3525','白天 3525'),('18277','夜间 18277')]:
        rows=hold[site]['scores']
        best=min(keys,key=lambda k:rows[k]['lpips'])
        base=rows['stream']
        candidate=rows['seg_history_refs']
        change.append([label,LABEL[best],f"{base['mae']:.2f} → {candidate['mae']:.2f}",
                       f"{base['corners']:.2f} → {candidate['corners']:.2f}",
                       f"{base['delta']:.2f} → {candidate['delta']:.2f}"])
    html+='<p>下表箭头左侧是无扩展的 Pi3X 当前路径，右侧是分割、历史与参考全开的候选。第二列按上表 LPIPS 独立选出该段的最低项。</p>'
    html+=table(['行程','本段 LPIPS 最低','MAE ↓','上角 ↓','相邻变化 ↓'],change,'metrics')
    html+=note('对比 Pi3X 当前路径，三项扩展全开以后，白天和夜间的前摄 LPIPS 分别下降约 17.0% 和 17.8%。夜间只开参考的 MAE 为 22.34，三项全开为 22.77。白天相邻变化误差几乎不变。两条新日志支持优先保留输入参考，不能证明额外分割和历史在每个指标上都占优。')
    if private:html+=held_images()
    return html+'</section>'

def held_images():
    html='<details open><summary>新行程的第 20 帧 · 实拍与生成</summary><p>左边是只用于评分的普通前摄，中间是 Pi3X 当前投影两步，右边是分割、十帧历史、输入参考的两步结果。三者采用同一目标相机。</p>'
    for s,name in [('3525','白天'),('18277','夜间')]:
        tag='jp'+s
        files=[ROOT/'tmp/cross/scenes'/(tag+'-front')/'reference.npy',*[N/'small'/k/tag/'front.npy' for k in ('stream','seg_history_refs')]]
        html+=f'<h4>{name} · {s}</h4><div class="flow">'
        for path,label in zip(files,['留出实拍','Pi3X 当前','分割、历史、参考']):
            html+=f'<figure><img class="fit" src="{frame(path)}" alt="{name} {label}"><figcaption>{label}</figcaption></figure>'
        html+='</div>'
    return html+'</details>'


def speed(d):
    html=section('speed','这台 3060 到底跑得多快')
    html+='<p>这台 RTX 3060 有 12 GB 显存。先问输入是不是已经投影好，再问生成的每张图是否都是最新观测。分母不同，数字会差一个数量级。</p>'
    html+=table(['测试路径','分辨率与口径','读数','可以说明什么'],[
        ('V10 小图','320 × 192 · 旧六段预投影','23.25 FPS','已生成整窗里的全部画面计数，包含编码、去噪和解码。'),
        ('V15 固定提示','320 × 192 · 旧六段预投影','6.72 FPS','同分辨率下为完整两步付出的代价，不含六路深度。'),
        ('本轮 Pi3X 两步','320 × 192 · 新六段预投影',f"{d['arms']['stream']['mean']['fps']:.2f} FPS",'相同模型使用不同投影。时间波动不宜解释为几何加速。'),
        ('V14 短窗口','四路录像到浏览器，连续 62 秒','2.42 Hz','151 次当前画面，P95 延迟约 295 ms。使用旧短窗和轻量重建。')])
    html+='<h3>原生跟车　一次等多久</h3>'
    native=[('V15 雷达插值',69.748,32.241,8229.31)]
    for key in ('stream','seg_history'):
        r=d['native'][key]
        native.append((LABEL[key],r['seconds'],r['first'],r['peak_mib']))
    html+=table(['台场 832 × 480','37 帧总计','首批时间','生成 FPS','峰值显存分配'],[
        [name,f'{sec:.2f} s',f'{first:.2f} s',f'{37/sec:.2f}',f'{mem/1024:.2f} GiB'] for name,sec,first,mem in native],'metrics')
    pi=d['pi3x']
    mask=d['segmentation']
    html+=f"""<p>以上均为预投影的生成时间，峰值为 PyTorch 记录的已分配显存。重建、装入权重、视频编码和浏览器显示另计。两种 Pi3X 几何都预先落盘，不能把第二行和第三行的耗时差归给分割。</p>
<p>上游开销也很大。三条路线的两种相机组合共 {pi['groups']} 组，Pi3X 六路单组推理中位数 {1000*pi['median_seconds']:.0f} ms，峰值分配 {pi['peak_mib']/1024:.2f} GiB。Mask R-CNN 共 {mask['cameras']} 张源图，分批计时折算的单图中位数 {1000*mask['median_seconds_per_image']:.1f} ms。两项都未计输入文件解码。缓存只为方便分段测量，两个模型没有常驻并行。</p>"""
    html+=note('<strong>以 10 Hz 新画面为例</strong>　每 100 ms 就会到达一组输入。光当前 Pi3X 的中位耗时就超过这个间隔。即便把两步变成一步，重建和等待整窗仍会限制刷新率。要分别测摄像头同步、重建、条件打包、网络、解码、排队和浏览器绘制。',True)
    html+='<h3>62 秒回放能回答多少漂移问题</h3>'
    html+='<p>重新分析了 V14 的四路回放。用 Lucas–Kanade 双向跟踪投影和生成图上共同可见的角点，比较两个画面相邻时刻的二维位移差。排除暗洞、中心下部自车和大于 0.6 秒的断档。起始匹配限制 4 像素，往返误差小于 1 像素。</p>'
    html+=table(['区间','相邻帧对','跳过断档','匹配 / 候选角点','中位误差','P90'],[
        [f"{r['start']:.0f}–{r['end']:.0f} s",r['pairs'],r['excluded_gaps'],f"{r['matched']:,} / {r['corners']:,}",f"{r['median_px']:.2f} px",f"{r['p90_px']:.2f} px"] for r in d['screen_motion']],'metrics')
    html+='<p>局部中位数没有连续升高。能跟踪的角点只占小部分，很难匹配的残影恰好可能被剔除。如果投影与生成一起滑动，这项检查也可能看不出来。它无法证明世界坐标没有累计漂移。</p>'
    html+='<p>下一次长测要用带连续真值位姿的行程，对固定路牌、路沿角点和标线建立跨时刻对应。在 1、5、10、30、60 秒分别报告重投影偏移、可见时长、失配率和断档。日本这个样本单段只有约 20 秒，拼接不同日志不能替代连续 60 秒。</p>'
    return html+'</section>'


def plan():
    html=section('plan','哪些保留，哪些再训练')
    html+=note('<strong>保留两条可回归的路径。</strong> 画质对照固定作者原始两步、完整 Wan、固定提示、关闭额外参考。离线教师候选在同一底座上增加分割、静态历史和源参考。V10、V13 继续当作旧一步参照，所有分支均保留自己的输入约定。')
    html+=table(['顺序','已经有的证据','现在要做的决策','还缺的验收'],[
        ('P0 · 几何','Pi3X 已实际接通，留出激光点和生成实拍有分开对照。','保留作者流式几何作无扩展基准，按需加静态历史。','稠密深度单用对照、遮挡断边、视角贡献图、历史点年龄。'),
        ('P0 · 旁车','分割改善框内均值，未证明身份交接。','保留类别掩码开关，继续评估 GMOS-S 或真实运动跟踪。','跨镜头匹配、遮挡恢复、虚假车形寿命和左右边角残影。'),
        ('P1 · 选教师','两条额外录制日志完成前摄验证。跟车位没有相同视角实拍。','带参考版本列为候选。按日志隔离，额外验证过的日志也应标记为已见。','连续一分钟真实位姿，更多跟车遮挡和转弯，核查是否复制输入视角。'),
        ('已训练 · V16','两组短窗学生分别更新 120 次，训练与评估行程分开。','保留仅终点对照，DMD 作为可选实验。','固定独立测试集，联合看语义、边缘、身份、时间稳定和运行开销。'),
        ('P2 · V17','V17 已支持最新输入和独立预览，V18 试验双解码。','短窗只读过去和当前，深度关键帧加位姿传播，异步重建，队列丢弃过期请求。','同一硬件按当前画面 Hz、P50/P95、观测年龄、峰值显存、丢帧数验收。')])
    html+="""<h3>如果把候选教师教给一步学生</h3>
<p><strong>数据。</strong> 保存同步多摄像头、内外参、逐时刻位姿、可见与动态掩码、实际输入参考、教师种子、教师两步潜变量和解码结果。留出相机另存为评估真值。按日志隔离，训练覆盖模糊、夜间、转弯、遮挡及四路缺视角。</p>
<p><strong>训练。</strong> 先从 1.3B 两步权重初始化，一步学生学习相同输入和噪声对应的教师终点。混入学生自己生成的历史，减少长时间回放时的误差累积。再训练辅助去噪器估计学生分布，用其与固定教师在加噪样本上的预测差提供 DMD 更新。只在训练期保留辅助网络。对比相同预算下只做终点回归的学生。</p>
<p><strong>控制未来信息。</strong> 离线教师可以看窗尾。在线学生预测 t 时只读不晚于 t 的观测。若教师利用未见的未来补出一辆车，学生无法从当前输入唯一推断它。应另做因果教师对照，记录未来信息带来的上限，重点监督当前可见表面。</p>
<p><strong>迁移到四路。</strong> 你的 Tesla 录像可能缺激光雷达、宽前摄以及逐帧标定。六路的数值不能直接套用。先按缺视角与缺雷达做回放对照，再考虑把高质量几何教师蒸馏给更轻的四路深度模型。</p></section>"""
    return html

def guide(checkout):
    html=section('links','从哪几份代码开始读')
    html+='<p>作者代码固定在 <a href="https://github.com/XUjiayi777/DriveRender/tree/1179cbdd0229e3dc89946d66f1fa25508086a627">1179cbd</a>。表内项目链接指向本仓库 main，后续提交可能改变行号。下面按数据流列出读法。页面已内嵌样式、交互脚本和图表数据。</p>'
    html+=table(['先问一个问题','建议打开','读到哪里可以停'],[
        ('为什么这个地方有洞？','<code>six_depth → six_project</code>','看点云 RGB 和 valid，先确认是重建错误还是生成在补内容。'),
        ('为什么每窗都长得不一样？','<code>v15.render → rollout → prepare_window</code>','核对噪声来源、相机、时间和继承的历史。'),
        ('V10 为什么能快？','<code>model → fixed_condition → train_student</code>','看哪些工作能缓存，哪些条件被裁剪，哪些改变需要训练。'),
        ('新方案是否值得留下？','<code>six_eval → six_results → six_holdout</code>','检查目标隔离、同种子、区域分数，以及新日志是否支持原结论。')])
    html+=links([('实验入口','six_eval.py','def run'),('补充验证','six_holdout.py','def prepare'),('区域评分','six_results.py','def regions'),('边缘评分','edge_check.py','def counts'),('运动检查','motion_audit.py','def audit'),('旧基准','V15.md','# V15'),('V15 下一步','roadmap-v19.md','### V15')],checkout)
    html+=f'<p>原始分数可查 <a href="{OUR}benchmarks/v15.json">生成路径</a>、<a href="{OUR}benchmarks/base15.json">六路几何与边缘</a> 和 <a href="{OUR}benchmarks/base15-holdout.json">独立行程</a>。输入来自 <a href="https://huggingface.co/datasets/turing-motors/Japan-Open-Driving-Dataset-Sample/tree/2c08f9d7592458d59502ef314fcf6fd986466631">Turing Motors 日本公开样本</a>。分割权重来源为 <a href="https://download.pytorch.org/models/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth">TorchVision COCO 模型</a>。</p>'
    html+="""<details><summary>已有数据时，如何复跑这一轮</summary>
<p>从本仓库根目录执行。先按 V15.md、Tokyo.md、V12 文档放好作者仓库、Pi3X、DA3、MoGe、Wan、UMT5、轿车资产、LPIPS、日本原始样本与 V15 对照结果。掩码权重保存到 tmp/base15/maskrcnn.pth。每条命令都是独立进程。原生两组分开启动以降低内存压力。</p>
<pre>$official = '你的作者仓库目录'
python run.py six_depth --official $official
python run.py six_masks
python run.py six_lidar
python run.py depth_v12 da3 --out tmp/base15/probe
python run.py depth_v12 moge --out tmp/base15/probe
python run.py depth_v12 assess --official $official --out tmp/base15/probe
python run.py six_project --official $official
python run.py six_project --official $official --segment
python run.py six_eval --official $official
python run.py six_eval --official $official --sites 15367 --modes follow --native --arms stream
python run.py six_eval --official $official --sites 15367 --modes follow --native --arms seg_history
python run.py motion_audit
python run.py six_results
python run.py six_media</pre>
<p>额外两条日志需要 3525 与 18277 下标 80 至 116 的七摄、雷达和元数据。普通前摄图像只用于打分，预测时由同组宽前摄替换。分割缓存可覆盖七路，投影只读取选定六路的 token。</p>
<pre>python run.py six_holdout prepare
python run.py six_depth --official $official --sites 3525 18277 --modes front
python run.py six_masks --sites 3525 18277
python run.py six_project --official $official --sites 3525 18277 --modes front
python run.py six_project --official $official --sites 3525 18277 --modes front --segment
python run.py six_check
python run.py six_eval --official $official --sites 3525 18277 --modes front --arms stream stream_refs seg_history seg_history_refs
python run.py six_holdout summarize
python reports/src/base_study.py --official $official --private</pre>
<p>公开版只需要已提交的统计文件和对应源码。省略 --private 即可重新生成。影像版另需之前 V15 的步骤对比与实拍对照视频、保存的各组数组，以及本轮的输出。重算前检查版本和缓存，换权重或输入时使用独立目录。</p></details></section>"""
    return html


def build(checkout,private):
    d=read(B/'base15.json')
    hold=read(B/'base15-holdout.json')
    extra=audit.chapters(checkout,private,uri,table)
    auditjs=(HERE/'audit.js').read_text(encoding='utf8')
    short=header(private,True)+extra+'</main></div><script>'+auditjs+'\n'+(HERE/'base.js').read_text(encoding='utf8').split('const chapters=')[0]+"""
document.getElementById('font').onclick=()=>document.body.classList.toggle('large')
document.getElementById('print').onclick=()=>window.print()
</script></body></html>"""
    if not private and any(k in short for k in ('data:image/','data:video/','<video ','<img ')):
        raise ValueError('Private media in public audit')
    small=ROOT/'output/audit/index.html' if private else HERE.parent/'13-chain.html'
    small.parent.mkdir(parents=True,exist_ok=True)
    small.write_text(short,encoding='utf8',newline='\n')
    print(small,small.stat().st_size)
    del short
    text=(header(private)+extra+versus(private,ROOT,read,uri,table)+evidence(private,ROOT,read,uri,table)+results(private,compact=True)+latest(private,ROOT,read,safe,uri,table)+intro(private)+pipeline()+matrix(checkout)+windows()+clarity(d)+
          depth(d,hold,private)+speed(d)+plan()+guide(checkout))
    js=(HERE/'base.js').read_text(encoding='utf-8-sig')
    js+='\n'+(HERE/'latest_pair.js').read_text(encoding='utf8')
    js+='\n;'+auditjs
    text+=f'<footer>DriveRender　/　V20　·　研究与离线回放　·　合成结果可能含虚假物体，不可作为驾驶依据。　<a href="#top">返回顶部 ↑</a></footer></main></div><script>{js}</script></body></html>'
    if not private and any(k in text for k in ('data:image/','data:video/','<video ','<img ')):
        raise ValueError('Private media in public edition')
    path=N/'study.html' if private else HERE.parent/'09-base.html'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(text,encoding='utf8',newline='\n')
    print(path,path.stat().st_size)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',type=Path,required=True)
    p.add_argument('--private',action='store_true')
    args=p.parse_args()
    if not (args.official/'driverender/rollout.py').is_file():p.error('Expected the DriveRender author checkout')
    build(args.official,False)
    if args.private:build(args.official,True)
