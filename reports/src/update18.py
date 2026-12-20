"""Render the same V17/V18 evidence in the standalone report and the full comparison."""
import argparse,base64,json
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
B=ROOT/'benchmarks'
LABELS={'v14':'V14 同噪声','endpoint':'V16 仅终点','dmd':'V16 加 DMD','zero':'历史射线置零',
        'same_fresh':'单张独立解码','zero_fresh':'置零并独立解码','guard':'旧版局部保护',
        'endpoint_detail':'密度加权细节','zero_detail':'置零并加权细节','dual':'V18 双解码','blend':'V18 等权融合','hybrid':'V18 双解码融合'}


def read(key):
    return json.loads((B/(key+'.json')).read_text())


def table(head,rows):
    return '<div class="scroller" tabindex="0"><table class="metrics"><thead><tr>'+''.join('<th>'+h+'</th>' for h in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in r)+'</tr>' for r in rows)+'</tbody></table></div>'


def media():
    src=[]
    for name in ['japan','mini','replay']:
        raw=(ROOT/'output/v18'/(name+'.mp4')).read_bytes()
        src.append('data:video/mp4;base64,'+base64.b64encode(raw).decode())
    return """<div class="panel dark"><div class="row"><select id="film18" aria-label="V18 片段"><option>日本前摄 · 20 个时刻</option><option selected>nuScenes · 60 个时刻</option><option>四路回放 · 真实停顿</option></select><button id="prev18">上一张</button><button id="next18">下一张</button><button id="bad18">0916 第 61 张</button></div>
<video controls playsinline id="watch18" style="display:block;margin:15px auto;max-width:100%;width:740px"></video><div id="desc18"></div></div>
<script type="application/json" id="clips18">"""+json.dumps(src)+"""</script>
<script>
(()=>{
 const at=id=>document.getElementById(id),v=at('watch18'),s=at('film18'),data=JSON.parse(at('clips18').textContent)
 function openVideo(t){
  v.pause();v.onloadedmetadata=()=>{v.currentTime=t};v.src=data[s.selectedIndex];
  at('desc18').textContent=s.selectedIndex===2?'上排为 V17 最新输入与 V18 双解码融合，下排为几何预览与补洞预览。四次回放按各自浏览器回执取最近一张，10 Hz 采样，各格顶部的编号代表相机观测。':'左上是实拍或 V15 教师，右上是 V16 仅终点。左下是 V18 双解码，右下再融合投影。每秒播放 2.5 个当前时刻。'
 }
 s.onchange=()=>openVideo(.05)
 at('bad18').onclick=()=>{s.selectedIndex=1;openVideo(18.05)}
 for(const [id,n] of [['prev18',-1],['next18',1]])at(id).onclick=()=>{v.pause();v.currentTime=Math.min(v.duration-.02,Math.max(.02,v.currentTime+n*(s.selectedIndex===2 ? .1 : .4)))}
 openVideo(18.05)
})()
</script>"""


def results(private=False,compact=False):
    live=read('v17')
    scenes=read('v18')['scenes']
    tracks=read('v18-tracks')
    s="""<section id="current18"><div class="eyebrow">新增　/　V17 与 V18 · 单卡实测</div><h2>让车辆更清楚，也检查多画出来的车</h2>
<p>继续用 V15 两步加源参考作离线教师，V16 只学终点的学生作在线对照。V17 改变调度，V18 试验解码、可见像素融合和跨相机匹配。两版都没有重新训练主干。V16 的 DMD 代理分支继续保留，未设为默认。</p>
<div class="cards"><div><small>日本实拍 LPIPS ↓</small><div class="num">0.2474 → 0.1794</div>双解码融合。含当前投影对画面的直接贡献。</div><div><small>跟车对教师 LPIPS ↓</small><div class="num">0.3534 → 0.3175</div>双解码，不额外叠加原始投影。没有跟车实拍。</div><div><small>四路用双解码融合</small><div class="num">2.61 FPS</div>每张都运行一步扩散。观测到回执 P95 为 1.32 秒。</div></div>"""
    if private and not compact:s+=media()
    elif private:s+='<p class="note">同机 V18 的三段最新视频见 <a href="../v18/index.html">输出报告</a>。本页下方仍有 V16 逐张盲看和早期多媒体。</p>'
    else:s+='<p class="note">公开版含数值和图表。本机 output/v18/index.html 另含三段视频，output/base15/study.html 提供 V16 逐时刻盲看。</p>'
    s+='<h3>与作者实现的对应关系</h3>'
    s+=table(['环节','官方 RealityView','当前分支','验证边界'],[
        ['输入与重建','预制投影，或原始多路、Pi3X、位姿','日本与 mini 沿用 V16。四路为车速积分和平面模型。','四路没有运行 Pi3X，也没有真实逐帧转向位姿。'],
        ['排程','按序预取下一整窗，输出完整视频','V17 单个推理任务，等候槽仅存最新一份。','新输入替换未启动任务。可跳过观测，不能消除 GPU 长尾。'],
        ['条件','每窗 5 个潜帧，接最近 3 个生成潜帧','每次 1 个，历史固定噪声，参考取当前及之前第 4 个观测。','V17 在最新观测触发，不再只限 4 的倍数。VAE 解码间隔变得不均匀。'],
        ['解码','完整 Wan 流式解码，可选 LightVAE','V18 同一潜帧分别带缓存和清缓存解码，保留前者色度，补后者的亮度细节。','只多解码一次。无第二次 DiT 调用。'],
        ['可见区域','几何与掩码先输入网络','等权或双解码融合还会在解码后利用当前可见 RGB。','有利于恢复实拍细节，也会带回错误投影。'],
        ['动态目标','离线 GMOS-S 及当前动态点，流式独立投影','六相机 Mask R-CNN 与激光点的世界坐标跟踪单独评估。','身份还未写入生成器。没有雷达的四路不能直接复用。']])
    s+='<h3>逐帧画质和连续性</h3><p>320 × 192，同一批既有行程，均只取第 1、5、9… 张当前画面。日本两段共 20 张对留出前摄，nuScenes 两段共 60 张对 V15 教师。各段同权。指标按参照分开解读。实验迭代过程中看过这批画面。</p>'
    for tag,name in [('jp','日本白天与夜间'),('mini','nuScenes 0103 与 0916')]:
        rows=[]
        for k,title in LABELS.items():
            clips=[v[k] for label,v in scenes.items() if label.startswith(tag)]
            row=[title]+[f'{mean(r[f] for r in clips):.4f}' for f in ('lpips','mae','corners','delta','edge')]
            if tag=='jp':row.extend(sum(r['boxes'][f] for r in clips) for f in ('matched','extra'))
            rows.append(row)
        s+='<h4>'+name+'</h4>'+table(['方案','LPIPS ↓','MAE ↓','上角 ↓','相邻变化 ↓','边缘 F1 ↑']+(['匹配 / 72','多余框'] if tag=='jp' else []),rows)
    s+="""<p>上角指左右上方各宽 1/4、高 1/3 区域的绝对像素误差。相邻变化是生成与参照帧间差分的平均绝对偏差。边缘 F1 在 Canny 边缘附近允许一个像素的偏移。匹配用同一检测器识别的车辆框做一对一 IoU ≥ 0.5 配对，重复车辆按帧计数。多余框是无法配对的检测，不能直接判定为虚构车。</p>
<h3>选择依据</h3>
<p><b>看道路结构。</b> 0916 第 61 张中，双解码使道路两侧重新出现部分轮廓，但不能看清每台车。融合后路中间的白线更明显，右侧仍有色块。0103 的路沿还会出现拉丝。直接清缓存虽锐利，路灯高光和相邻帧误差也更大。</p>
<p><b>看真实前摄。</b> 投影有效处做 50% 等权混合，检测框匹配 50/72，多余 7 个。双解码融合匹配 45/72，多余 18 个。双解码融合更有利于边缘 F1，等权混合更有利于像素误差和检测一致性。V15 在相同日本前摄上的 LPIPS 为 0.2030，不能从融合分数较低就推断外部跟车视角超过 V15。</p>
<p><b>看能否通用。</b> 双解码只加两次解码结果之间的亮度高频差，裁至 ±48 再乘 0.62。融合用局部可见密度给观测最多 48% 的权重并在动态边界减弱。等权混合忽略密度。在跟车组它反而拉大感知距离。密度细节、高频补偿和缓存方案均保留用于复核。</p>
<div class="note warn">因此不替换默认入口。优先看 V15 两步的跟车轮廓，用一步学生试速度。需要预览时明确显示几何来源，不能从模糊填充推断盲区里没有车。</div>
<h3>V17 如何减少积压</h3><p>每个相机时刻先完成四路解码、车速积分和投影。单一 GPU 工作线程按序更新解码状态。若它还在工作，等待槽只保留最新输入。一次生成包含一个当前输出，回顾输出一律不计入生成帧率。预览模式独立于去噪任务绘制，按每四次观测请求一次低频生成。这里重放同一段 62 秒的 601 个时刻，各轮投影逐像素一致。</p>"""
    rows=[]
    for key,title in [('latest','V17 最新输入'),('hybrid','V18 双解码融合'),('preview','V17 几何预览'),('filled','V18 补洞预览')]:
        a=live[key]
        rows.append([title,a['generated'],a['superseded'],a['shown'],f"{a['generation_hz']:.2f}",f"{a['display_hz']:.2f}",
                   *[round(a['display_ms'][p]) for p in ('p50','p95')],round(a['gap_ms']['max'])])
    s+=table(['模式','生成张数','被替换请求','绘制张数','生成 Hz','显示 Hz','P50 ms','P95 ms','最长间隔 ms'],rows)
    s+="""<p>时延从预定观测到浏览器两次绘制回调的回执，排除文件索引、预热、相机曝光及显示器扫描。两种直接生成模式每次输入均可成为候选，预览只有 151 次候选。V18 补洞预览有 367 张用到不同程度的生成信息，来自 133 次不同的生成结果，余下仅用几何。预览 9.59 Hz 的同时纯模型完成 2.38 次/秒。输入本身最长断档 1.19 秒。</p>
<p>补洞按前进距离把最近一张生成背景投到当前路面，超过 0.55 秒、位移超过 10 m 或跨输入断档就停用。可见区域只在两次观测颜色接近时补有限的差值。未观测位置用低分辨率颜色填充，允许在两次都没有观测的位置少量混入模糊的生成背景。两边的黑色空缺变成虚化区域，仍缺真实内容。护栏和路沿的平面假设会失效。</p>
<h3>长停顿定位到哪里</h3>"""
    prof=read('v17-stages')['summary']
    s+=table(['同机交替 · 29 张/组','单次 P50 ms','P95 ms','编码 P50','去噪 P50','解码 P50'],
             [[name,*[round(x,1) for x in [r['wall'][0],r['wall'][1],r['encode'][0],r['denoise'][0],r['decode'][0]]]] for name,r in prof.items()])
    s+='<p>短测按相同噪声轮换顺序，输出与旧结果逐像素一致。实际回放的尖峰主要出现在去噪段。双解码融合 163 次请求中有 13 次模型阶段超过 500 ms。间隔约 160 ms 的整卡采样显示，慢调用时 GPU 利用率中位 4%，其余时段 97%，两组核心频率中位都为 1,957 MHz。该统计存在采样滞后，不能据此确认驱动、系统调度或其他负载是根因。补洞预览后半段也有单元测试运行，各次回放只能作为本机观测。</p>'
    s+='<h3>V18 跨镜头车辆交接</h3><p>用 nuScenes mini 的六路关键帧，按实例分割将雷达点投到当前检测的车辆表面，用三维点中位数代表位置。相机间合并间距小于 1.45 m 的表面中心，再以恒速外推和一对一最小代价关联。普通阈值 3.4 m，保守版限 1.8 m，且次优候选至少远 0.45 m。断一帧就终止，不凭历史在空白处继续画车。标注身份只参与评分。</p>'
    rows=[]
    for scene,items in tracks.items():
        for k,title in [('separate','分相机'),('shared','共享坐标'),('strict','保守关联')]:
            a=items[k]
            rows.append([scene,title,a['keyframes'],f"{a['kept']} / {a['adjacent']}",f"{a['retained']} / {a['changes']}",f"{a['wrong_links']} / {a['linked']}",f"{a['merged']} / {a['simultaneous']}"])
    s+=table(['场景','方案','关键帧','相邻保持','跨镜头保持','错连 / 有关联','同刻合并'],rows)
    s+='<p>将标注三维车框投影到每台相机，IoU 至少 0.5 时与检测框配对。用有效激光点最多的相机代表该帧，统计连续检测并成功匹配标注的同一实例。相机切换也可能来自视野重叠。漏检、全遮挡和长间隔不在分母内。错连表示旧轨迹 ID 在上一张对应了其他标注实例。0655 是增加的跟踪复核场景，曾用于扩散训练。两类实验均没有把身份信息送给学生。</p>'
    s+='<p>三段合计 283 次主摄像头变化。普通关联保持 192 次，错连 147/1,271。严格关联保持 177 次，错连 77/1,084。分母随放弃的链接变化。下一轮先核查错连及盲区恢复，再决定是否允许已匹配表面参与跨帧补洞。带真实位姿的多段 60 秒空间漂移、独立训练种子和更高分辨率仍待验证。</p></section>'
    return s


def build(private):
    css=(HERE/'base.css').read_text(encoding='utf8')
    title='V17 + V18　/　从延迟到车辆交接'
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>"""+title+"""</title><style>"""+css+"""
main.wrap{max-width:1060px}#watch18{background:#0b232a}.panel.dark button,.panel.dark select{color:#132c30;max-width:100%}.cards .num{font-size:clamp(19px,2vw,25px)}
.hero{padding:45px 0;background:#102932;color:white}.hero h1{font-size:clamp(30px,4vw,52px);margin:12px 0}.hero .wrap{max-width:1060px}.hero p{max-width:52em}.hero .eyebrow{color:#7deac8}section{overflow-wrap:anywhere}h4{margin:24px 0 8px}.bar a{font-size:15px}
</style><body><nav class="bar"><div class="wrap"><a href="#top">DriveRender / 12</a><div class="row"><button id="bigger">切换字号</button><button onclick="window.print()">打印</button></div></div></nav>
<div class="hero" id="top"><div class="wrap"><div class="eyebrow">V17　+　V18　/　RTX 3060　·　320 × 192</div>
<h1>画面更新了，车还在原位吗？</h1><p>把扩散生成、投影预览和车辆身份分开评估。先看日本前摄与跟车，再看四路摄像头的回放间隔，最后检查六路交接。</p></div></div>
<main class="wrap">"""+results(private)+"""<footer>生成画面仅适用于离线研究，不可用于驾驶。 <a href="#top">返回页首</a></footer></main><script>document.querySelector('#bigger').onclick=()=>document.body.classList.toggle('large')</script></body></html>"""
    if not private and ('data:video/' in html or 'data:image/' in html):raise ValueError('Private media')
    dest=ROOT/'output/v18/index.html' if private else HERE.parent/'archive/12-v18.html'
    dest.write_text(html,encoding='utf8',newline='\n')
    print(dest,dest.stat().st_size)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--private',action='store_true')
    args=p.parse_args()
    build(False)
    if args.private:build(True)
