"""Render the end-to-end parameter audit and the temporal replay, also in the long study."""
from pathlib import Path
from html import escape
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
MEDIA=ROOT/'output/audit'
UP='1179cbdd0229e3dc89946d66f1fa25508086a627'
LOCAL='fd0d4a2e9e30038a1891c70b0e8f49deb60f93c1'
MENU=[('v21','V21　官方与上一版'),('v20','V20　五项对照与结论'),('flowaudit','A　逐站技术对照'),('inventory','B　模型与权重'),('fullclip','C　连续视频复核'),('cause','D　追查旁车与闪烁')]


def local_source(name):
    # Old audits link to a pinned commit with flat paths. Match the local module by filename.
    if (ROOT/name).is_file():return ROOT/name
    if name.endswith('.md'):
        match,=(ROOT/'docs').rglob(name)
        return match
    match,=(ROOT/'rvr').glob('*/'+name)
    return match


def sources(checkout,refs):
    links=[]
    for ref in refs:
        path,needle=ref.split('@',1)
        upstream=path.startswith(('driverender/','realityview/'))
        file=checkout/path if upstream else local_source(path)
        lines=file.read_text(encoding='utf-8-sig').splitlines()
        line=next((n for n,v in enumerate(lines,1) if needle in v),None)
        if line is None:raise ValueError(ref)
        repo=('XUjiayi777/DriveRender/blob/'+UP if upstream else 'tutan123/realityviewrender/blob/'+LOCAL)
        title=('作者' if upstream else '本地')+' · '+Path(path).name+' L'+str(line)
        links.append(f'<a target="_blank" rel="noopener" href="https://github.com/{repo}/{path}#L{line}" title="{escape(path)}">{title} ↗</a>')
    return '<div class="sources">'+''.join(links)+'</div>'


def groups():
    result=[]
    for line in (HERE/'audit_flow.txt').read_text(encoding='utf-8-sig').splitlines():
        if line.startswith('@'):result.append((line[1:],[],[]))
        elif line.startswith('!'):result[-1][1].extend(line[1:].split('|'))
        elif line:
            row=line.split('|')
            if len(row)!=5:raise ValueError(line)
            result[-1][2].append(row)
    return result


def pipeline(checkout):
    parts=groups()
    n=sum(len(x[2]) for x in parts)
    s=f"""<section id="flowaudit"><div class="eyebrow">A　/　版本、调用路径与参数</div>
<h2>同样是 1.3B，在哪一步开始分叉？</h2>
<div class="note"><strong>跟车画质基准回到官方两步和对齐后的 V15。</strong> 在这三段相同分辨率的日本跟车画面里，V18 的旁车轮廓、画面边缘和跨帧稳定性明显较差。继续把它用作速度实验。两段普通前摄的平均分无法替代跟车判断。</div>
<p>本机官方仓库已快进至 <a href="https://github.com/XUjiayi777/DriveRender/commit/{UP}">1179cbd</a>。与 5606c4d 相比只删除 README 四行说明。main 的模型与推理文件没有变化。远端另有 page 分支，本表核对的是 main 的受控源码，未采用根目录未跟踪的同名文件。本地推理路径按 <a href="https://github.com/tutan123/realityviewrender/tree/{LOCAL}">fd0d4a2</a> 核对。</p>
<div class="row"><a href="#inventory">核对 951 个张量 ↓</a><a href="#fullclip">看 111 个连续时刻 ↓</a><a href="#cause">查看品川原相机 ↓</a></div>
<h3>从相机到屏幕</h3><div class="auditpaths">
<div><b>共用前端</b><span>六路同步与标定 → Pi3X → 激光雷达校正 → 反投影与遮挡 → 合成车身 → RGB、有效与运动掩码</span></div>
<div><b>官方组件</b><span>Wan 编码 → 3 个历史 + 5 个输出 + 5 个几何潜变量 → 两步 Euler → Wan 连续解码</span></div>
<div><b>V15 加参考</b><span>同上，另编码每窗首尾源前摄及其相机射线 → 两步生成 → 末 3 个生成潜变量传给下一窗</span></div>
<div><b>V18 学生</b><span>Tiny 编码当前投影与两张源图 → 固定历史噪声、稀疏条件 → 一步预测 → 两次解码 → 局部观测融合</span></div>
</div><p>图中三条路径对应下面的新视频。原生 832×480、早期 V15 雷达版、当前四路 Tesla 和 V19 分支在相关行单独标注。各节源文件链接固定版本和行号。表内属于代码行为，最后一列另列推论、风险和检验办法。</p>
<div class="row audittools"><input type="search" id="findFlow" placeholder="搜索参数、模块或现象" aria-label="搜索技术差异">
<select id="groupFlow" aria-label="技术阶段"><option value="">所有阶段</option>"""
    for i,(name,_,_) in enumerate(parts,1):
        s+=f'<option value="{i}">{i}　{name}</option>'
    s+=f'</select><button id="clearFlow">重置</button><output id="foundFlow">{n} 项</output></div>'
    ix=0
    for i,(name,files,rows) in enumerate(parts,1):
        s+=f'<div class="flowgroup" data-part="{i}"><h3>{i:02d}　{name}</h3>'
        for title,base,v15,v18,note in rows:
            ix+=1
            s+=f"""<article class="flowcase" id="step{ix}"><h4><a href="#step{ix}">{ix:02d}</a>　{title}</h4>
<div class="flowcols"><div><b>官方</b>{base}</div><div><b>V15</b>{v15}</div><div><b>V18 与后续</b>{v18}</div></div>
<div class="interpret">{note}</div></article>"""
        s+=sources(checkout,files)+'</div>'
    return s+'</section>'


def inventory(d,table):
    m=d['model']
    labels={'keep':'沿用','fold':'折叠','merge':'合并增量','replace':'替换'}
    rows=[]
    for row in m['rows']:
        layer=row['name'].replace('blocks.*','blocks.29' if row['action']=='merge' else 'blocks.0–28' if row['n']==29 else 'blocks.0–29')
        rows.append([f'<code>{layer}</code>',' × '.join(map(str,row['shape'])),row['n'],f"{row['count']:,}",labels[row['action']]])
    s="""<section id="inventory"><div class="eyebrow">B　/　网络结构与权重</div><h2>保留 30 层，改变了哪些参数？</h2>
<p>读取 1.3b_2step.safetensors 与 endpoint.safetensors 的文件头，并在本机装载学生后核对计数。左列和中列都是原版模型，右列用同一底座加载适配器。参数量只计 DiT 范围，不计 VAE、UMT5、Pi3X 或缓存。</p>
<div class="cards"><div><small>原版 · 951 个 BF16 张量</small><div class="num">1.493 B</div>1,493,491,264 个参数</div>
<div><small>V18 折叠后</small><div class="num">1.255 B</div>1,255,395,904 个参数，另有 659,968 个缓冲元素</div>
<div><small>学生适配器参数量</small><div class="num">266,304</div>四个张量，约占原版参数的 0.018%</div></div>
<h3>从输出尺寸算到注意力长度</h3>"""
    s+=table(['路径','空间网格','历史','目标','几何','源图','每步总数','求值次数'],[
        ['官方原生','52 × 30',4680,7800,7800,0,20280,2],
        ['官方组件小图','20 × 12',720,1200,1200,0,3120,2],
        ['V15 加参考','20 × 12',720,1200,1200,480,3600,2],
        ['V18 稀疏后','20 × 12',360,240,240,240,1080,1]],'metrics',(3,))
    s+='<p>从 3,600 到 1,080，单层完整自注意力的 Q×K 位置对降到 9%。但每次只预测一个潜变量，V15 同时预测五个。还要计入 FFN、视频编码、双解码及等待时间，不能用这个比例换算 FPS。</p>'
    s+='<h3>四个适配器张量如何生效</h3>'
    shapes={k:' × '.join(map(str,v)) for k,v in m['adapter'].items()}
    s+=table(['张量','形状','作用'],[[k,shapes[k],v] for k,v in [
        ('a','把最后一层 FFN 的 8,960 维中间特征投到 16 维。'),('b','恢复到 1,536 维。加载时把 B×A 直接加到 blocks.29.ffn.2.weight。'),
        ('weight','覆盖输出层 64×1,536 矩阵。'),('bias','覆盖 64 维输出偏置，不额外叠一层。')]],'metrics')
    s+='<details id="weightmap"><summary>展开全部张量组与形状 · 同构层合并，计数总和 951</summary><p>沿用指加载自底座。折叠指 V18 运行期由固定条件和缓冲值代替，不代表这些层的作用全部消失。此表没有逐元素比对不同精度的前向输出。</p>'
    s+=table(['原版键名','单张量形状','张量数','原参数量','V18'],rows,'auditweights')
    return s+'</details></section>'
def clip(name,uri,marks):
    buttons=''.join(f'<button data-idx="{i}">{label}</button>' for i,label in marks)
    src=uri((MEDIA/(name+'.mp4')).read_bytes(),'video/mp4')
    return f"""<div class="panel dark auditplayer"><div class="row">{buttons}<button data-jump="-1">上一张</button><button data-jump="1">下一张</button>
    <select aria-label="播放速度"><option value="1">原速</option><option value=".5">半速</option><option value=".25">四分之一速</option></select><output></output></div>
    <video id="audit{name}" muted controls playsinline preload="metadata" src="{src}"></video></div>"""


def review(d,projection,private,uri,table):
    s="""<section id="fullclip"><div class="eyebrow">C　/　每条 37 张，按 10 Hz 回看</div>
<h2>把官方、V15 与 V18 放到同一个时间轴</h2>
<p>三段画面共 111 个时刻，逐张检查。左、中列取自此前保存的 V15 对齐实验，右列重新推理。与旧的 52 秒抽样片不同，这次每个观测都运行 V18。三列均为 320×192，投影来自同一组 Pi3X 与激光雷达的跟车条件，统一放大 1.5 倍显示。未插帧，视频没有音轨。</p>"""
    if private:
        s+=clip('three',uri,[(0,'台场'),(14,'台场 15'),(57,'品川 21'),(94,'涩谷 21')])
        old=uri((ROOT/'output/v15/quality.mp4').read_bytes(),'video/mp4')
        s+=f'<details><summary>你记得的早期 V15 是哪一版？展开看之前的六格原片</summary><p>下排从左至右是固定提示两步、固定提示直接一步、两步加源参考。三段均为早期投影，机位与上面有差异。可看白线与建筑，不要按车身大小横比。</p><video controls muted playsinline preload="none" style="width:100%" src="{old}"></video></details>'
    else:s+='<div class="note">代码仓库版不载入录像。本机影像版在 output/audit/index.html，包含三列视频、噪声试验和七组原相机对照。</div>'
    s+=table(['时间与位置','官方组件与 V15 加参考','V18 的具体问题'],[
        ['0–3.7 秒 · 台场','白线向下移时保留分隔，路沿走向连续。两列车后仍有绿斑，路面也有网纹。','第 5、10、15、20 张附近，两下角反复出现彩块，树冠和路沿纹理随帧改写。斑马线大致方向仍对。'],
        ['3.7–7.4 秒 · 品川','第 20–22 张仍能看到右侧 SUV 的车顶和窗框。之后轮廓拉长、底部带紫绿色，形状也不可靠。','在 5.6–5.8 秒，右侧邻车区域变成近似路面的灰色，后面又出现紫影。左墙不断破碎。属于目标连续性受损。'],
        ['7.4–11.1 秒 · 涩谷','车前斑马线较完整，路口红色车辆轮廓延续。边缘人物与车辆有块状变形。','中央自车仍清楚，但两侧人车混成纹理，斑马线边缘闪动，约 9.4 秒尤其明显。']])
    s+='<p>这三段里，左列和中列相近，没有足够证据认定加源参考一定优于官方。两列对目标轮廓和运动的保持都优于右列。旧 V15 的不同机位影片也能看到右侧拉伸，不宜把它当作同机位真值。</p>'
    s+='<div class="note warn">这个密集复测使用 V17 最新请求的 13 帧取样方式，启动时重复首张。学生缓存每个观测推进一次，训练与旧片按每 4 个时刻推进一次，真实在线又会跳过过期请求。密集复测揭示连续调用下的风险，不能替代旧片或充当实测 10 FPS。</div></section>'
    s+='<section id="cause"><div class="eyebrow">D　/　输入证据与单变量试验</div><h2>右边的 SUV 在哪里丢了？</h2><p>品川第 21 帧，右前摄像头能看到车头，右后摄像头拍到车侧。选取目标图右下固定区域，横向 [210,320)、纵向 [120,192)，检查缩图后 valid。这个区域覆盖目标车常出现的位置，也包含路面，不是标注车框。</p>'
    if private:
        s+='<div class="row" id="camTabs">'+''.join(f'<button data-cam="{r["frame"]}">第 {r["frame"]} 帧</button>' for r in projection)+'</div>'
        s+='<p><strong>上排</strong>　右前原图、右后原图、原投影缩略图、有效掩码（白色为有效）<br><strong>下排</strong>　正前原图、官方组件、V15 加参考、V18</p><div class="scroller auditcams">'
        for r in projection:
            num=r['frame']
            src=uri((MEDIA/f'camera{num}.png').read_bytes(),'image/png')
            hide='' if num==21 else 'hidden'
            s+=f'<img id="cam{num}" {hide} src="{src}" alt="品川第 {num} 帧多视角和几何输入对照">'
        s+='</div><small>黄色框为固定观察区。原图与投影为展示缩放，掩码由实际面积门槛计算，统计使用未压缩数组。</small>'
    rows=[]
    for r in projection:
        keep=r['kept_by_camera']
        rows.append([r['frame'],r['points_valid'],sum(keep),keep[2],keep[4],r['observed'],f"{r['observed']/r['total']:.2%}"])
    s+=table(['帧','有效点中心','过滤后','其中右前','其中右后','有效像素 / 7920','覆盖率'],rows,'metrics',(3,))
    s+='<p>只数能落到框内的三维点中心，和双线性投影后覆盖的像素数是不同统计。从第 17 到第 21 帧，滤点之前已有深度且投到框内的点从 40,624 减至 70。过滤后仅剩 51，缩图支持率达标的像素仅 10 个。第 29 帧主要贡献已转到右前摄像头。此处只证明目标视角观测大幅减少，不能据此断定是标定、遮挡、深度置信度或哪一个算子独自导致。</p>'
    s+='<p><strong>能解释到哪一步？</strong> 侧面相机不是空的，但投影在车辆交接时留下大洞。V18 没有侧摄像头的独立参考 token，最后的投影融合也填不了这个洞。官方和 V15 在同样的坏投影下保留车形，与更长的时空上下文相符。具体是窗口、历史、编码器还是步数贡献更大，仍需分别消融。</p>'
    s+='<h3>只改变噪声切片，彩块的出现时刻会变吗？</h3><p>按场景固定种子、条件、模型和解码。第一列按 1–5 循环，第二列按 3、4、5、1、2 循环，第三列始终取第一片。每段重建独立的解码状态。第一列和第三列首帧逐像素相同。没有更改线上默认值。</p>'
    if private:s+=clip('noise',uri,[(9,'台场 10'),(14,'台场 15'),(57,'品川 21'),(94,'涩谷 21')])
    entries=d['temporal']
    labels=['官方组件','V15 加参考','V18 轮换','轮换提前两片','固定第一片']
    keys=['official','refs','cycle','shift','fixed']
    rows=[[name,*[f"{v[k]['full']:.1f}" for k in keys]] for name,v in zip(['台场','品川','涩谷'],[entries[k] for k in ('jp15367','jp1341','jp2144')],strict=True)]
    s+='<h4>全画面逐像素的时间二阶差分</h4>'
    s+=table(['片段',*labels],rows,'metrics')
    s+='<p>对 35 个内部时刻取 |I(t+1)−2I(t)+I(t−1)| 的像素与通道均值。真实运动、模糊和停住不变都会影响它，没有做光流补偿。数值低不等于还原得好。</p><h4>台场两下角，高色差像素占比</h4>'
    s+=table(['每 5 张一组','第 1 张','第 2 张','第 3 张','第 4 张','第 5 张'],[[name,*[f'{x:.2f}%' for x in entries['jp15367'][k]['saturation']]] for k,name in zip(keys,labels,strict=True)],'metrics',(2,3))
    s+='<p>下方四分之一的左右各 80 列中，统计 RGB 最大与最小通道差大于 100 的比例。去掉首尾，各位置恰好 7 次。该区域和阈值是在看过异常后选的，正常彩色物体也会计入。原周期峰值在第 5 张，轮换提前后移到第 3 张。固定第一片虽然更平稳，彩斑却持续存在。噪声顺序影响失真时机，单纯固定不能修复几何。</p>'
    s+='<h3>怎么逐项找回画质</h3>'
    s+=table(['次序','保持不变','只改什么，以及看什么'],[
        ['1　旁车缺口','用 V15 两步，固定品川相机与种子。','先查深度和可见性，再分别引入右侧源图或有身份验证的动态重投影。量侧车轮廓、空洞覆盖和错误残影。'],
        ['2　时序历史','同一短窗学生、相同投影。','依次对比历史射线归零、固定历史与滚动生成历史、训练节奏与密集节奏。滚动历史会改变训练分布，先做离线验证。'],
        ['3　生成与解码','保持官方完整窗、同一组参考与同一种子。','比较原两步、直接一步和同条件 PSR。另固定潜变量，只换 Wan 与 Tiny 解码，再独立测试双解码和融合。'],
        ['4　决定部署','用未参与训练的新行程做跟车盲评。','引入无参考、加参考和速度候选。先检查旁车消失、错误车形和角落闪烁，再看端到端延迟。']])
    return s+'<p>复现说明在仓库 <code>docs/AUDIT.md</code>。合成画面不可作为驾驶依据。</p></section>'


def chapters(checkout,private,uri,table):
    def read(name):return json.loads((ROOT/'benchmarks'/name).read_text())
    d=read('audit.json')
    from results20 import chapter
    from comparison21 import chapter as comparison
    latest=comparison(ROOT,lambda path:json.loads(path.read_text(encoding='utf8')),table,private,uri)
    return latest+chapter(read('v20.json'),private,uri,table,ROOT)+pipeline(checkout)+inventory(d,table)+review(d,read('audit-projection.json'),private,uri,table)
