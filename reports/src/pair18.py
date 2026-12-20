"""Official vs student. No footage in the public report."""
from statistics import mean, median

def media(root,uri):
    import cv2
    import numpy as np
    src=uri((root/'output/compare18/official-v18.mp4').read_bytes(),'video/mp4')
    s="""<div class="panel dark"><div class="row"><select id="part19" aria-label="跳到片段">
<option value="0">00　台场 · 原生</option><option value="4">04　原生 · 加历史</option>
<option value="8">08　台场 · 同尺寸</option><option value="12">12　同尺寸 · 加历史</option>
<option value="16">16　品川 · 同尺寸</option><option value="20">20　日本 · 日</option>
<option value="24">24　日本 · 夜</option><option value="28">28　mini 0103</option>
<option value="40">40　mini 0916</option></select>
<button id="back19">上一张</button><button id="fwd19">下一张</button><output id="where19"></output></div>
<video id="duel" style="width:100%;display:block;margin:14px auto" controls muted playsinline preload="metadata" src='""" + src + """'></video>
<small>全屏看局部。每张停留 0.4 秒，放大用双线性插值，没有补帧或额外锐化。</small></div>
<script>
(()=>{
 const el=id=>document.getElementById(id),v=el('duel'),s=el('part19')
 const at=()=>Math.min(129,Math.floor(v.currentTime*2.5+.00001))
 function show(){
  let i=at(),j=0
  while(j+1<s.length && Number(s.options[j+1].value)*2.5<=i)j++
  s.selectedIndex=j
  el('where19').textContent='原片第 '+(1+4*(i-Number(s.value)*2.5))+' 帧'
 }
 function seek(i){v.pause();v.currentTime=.04+.4*Math.max(0,Math.min(129,i))}
 s.onchange=()=>seek(Number(s.value)*2.5)
 el('back19').onclick=()=>seek(at()-1)
 el('fwd19').onclick=()=>seek(at()+1)
 v.onseeked=v.ontimeupdate=show
 show()
})()
</script><h3>把第 21 帧放回实拍旁边</h3><p>从左至右为实拍、官方组件、V18。小屏可左右滑动。看白天右侧出租车的尾灯和斑马线，夜间看灯箱光晕与路口车辆。</p>"""
    for key,title in [('jp3525-front','白天'),('jp18277-front','夜间')]:
        f=root/'output/compare18'/key
        x=np.hstack([np.load(root/'tmp/cross/scenes'/key/'reference.npy')[20],np.load(f/'base.npy')[20],np.load(f/'hybrid.npy')[5]])
        ok,buf=cv2.imencode('.png',x[:,:,::-1])
        if not ok:raise ValueError(key)
        s+=f'<details open><summary>{title} · 实拍　/　官方组件　/　V18</summary><div class="scroller"><img width="960" style="display:block;max-width:none" alt="{title}对照" src="{uri(buf.tobytes(),"image/png")}"></div></details>'
    return s


def versus(private,root,read,uri,table):
    d=read(root/'benchmarks/official18.json')
    scenes=d['scenes']
    labels={'jp15367-stream':'台场 · 当前','jp15367-history':'台场 · 历史','jp1341-stream':'品川','jp3525-front':'白天','jp18277-front':'夜间','mini0103':'mini 0103','mini0916':'mini 0916'}
    methods={'base':'官方组件','hybrid':'V18 融合','single':'V19 单解码'}
    if set(scenes)!=set(labels):raise ValueError('Missing pairs')
    front=[v for v in scenes.values() if v['reference']=='real']
    def avg(k,m):return mean(v['quality'][k][m] for v in front)
    s="""<section id="versus"><div class="eyebrow">新增　/　七组同尺寸，另有两组原生</div>
<h2>官方两步与 V18，一起看同一时刻</h2>
<p><strong>先看 10 秒的斑马线，再看 18 秒的右侧车辆。</strong> 同尺寸下，官方版白线和车尾更利落，品川的银色车在 V18 里几乎看不到。不过，官方台场路面也出现网纹、彩边和车后异物。跟车没有实拍，不能断言两边哪一辆车是真的。</p>"""
    if private:s+=media(root,uri)
    else:s+='<div class="note">公开页保留数值。离线影像版 <code>output/base15/study.html</code> 内嵌 52 秒对照和两行实拍。复现见 V19.md。</div>'
    s+=table(['视频位置','左侧与右侧','观察重点'],[
        ['00–08 秒','台场原生 832×480 对 V18 320×192','先用当前点云，后加分割与静态历史。左侧像素数为 6.5 倍，投影细节也更多。'],
        ['08–20 秒','台场两组与品川一组，均为 320×192','控制分辨率，白线、车形和树冠仍有差异。左侧用官方组件的小尺寸适配器。'],
        ['20–28 秒','日本两条留出前摄，每段 10 张','普通前摄只用于打分，输入使用另一台广角等相机。看路面标线、车辆和高光。'],
        ['28–52 秒','nuScenes 两段跟车，各 30 张','观察黄线、停放车辆和树影。左侧也可能补出错误细节。']])
    s+='<p>419 个输入时刻，取第 1、5、9 … 帧得到 110 对。原生另有 20 对重复时刻，合计展示 130 对。台场与品川在训练路线内，台场两种几何是同一行程。其余四条来自 V16 留出集，已用于多次选型。</p><h3>哪些输入相同？哪些计算换了？</h3>'
    s+=table(['环节','官方两步','当前 V18 双解码融合','为什么重要'],[
        ['空间输入','日本用 Pi3X 与激光雷达，mini 用已有六路几何。原生走作者 rollout.generate。','同尺寸两边共享投影、可见与动态掩码、目标机位。按有效面积缩图，支持率低于 10% 置空。','小尺寸左侧通过本地适配器调用官方模型与调度，未重测重建阶段。'],
        ['条件','固定黑色轿车提示，不加源参考。','空文本固化，另给 t−4 与 t 两张源图。','训练教师 V15 另有源参考，下文“对教师”分数不能混入“对官方”。'],
        ['时间','每窗 5 个待生成潜变量，先出 17 帧，续窗出 20 帧，沿用末 3 个生成潜变量。','每次编码当前几何，3 个历史位置固定为噪声，解码保留缓存。','官方在早期时刻能用后续观测，学生只约束预投影后的生成输入前缀。'],
        ['随机与相机','同尺寸按同种子采样。历史位置不附相机射线。','复用 V15 噪声模板，依次取 5 个切片，历史射线仍按短窗实现。','同种子并不保证全部输入一致，原生与小图的噪声形状也不同。'],
        ['采样','1.3B 原始权重，Euler 从 1 到 5/6 再到 0。','V16 仅终点适配器，稀疏条件，一次从 1 到 0。没有开 DMD。','不能把差距归因于少一步或 DMD。'],
        ['解码','完整 Wan 时序解码。','Tiny 流式底图叠加同一潜变量独立解码的限幅亮度高频，再混入最多 48% 的可见投影。','可见区域能补细节，空洞没有真实纹理可抄。双解码只运行一次扩散。']])
    s+='<h3>20 个留出时刻，逐张对实拍</h3><p>LPIPS 越低越接近实拍视觉特征，边缘 F1 越高越吻合。MAE 按 0–255 计，时差是相邻采样的 RGB 变化与实拍变化的绝对差。上角取顶部三分之一的左右各四分之一。</p>'
    rows=[]
    for name,v in scenes.items():
        if v['reference']!='real':continue
        for k,title in methods.items():
            q=v['quality'][k]
            b=q['objects']
            rows.append([labels[name],title,f"{q['lpips']:.4f}",f"{q['edge']:.3f}",*[f"{q[m]:.2f}" for m in ('mae','corners','delta')],f"{b['matched']} / {b['real']}",b['extra']])
    s+=table(['片段','方法','LPIPS ↓','边缘 ↑','MAE ↓','上角 ↓','时差 ↓','车框匹配 ↑','额外框 ↓'],rows,'metrics',(1,4))
    s+='<p>同一 Mask R-CNN 检测器，按每帧 IoU ≥ 0.5 一对一匹配。额外框可能来自检测误差，不能直接当作虚假车数。</p>'
    s+=table(['两段均值','LPIPS ↓','全图 ↓','可见区 ↓','空洞 ↓','动态可见 ↓','时差 ↓'],[[title,f"{avg(k,'lpips'):.4f}",*[f'{avg(k,m):.2f}' for m in ('mae','observed','missing','moving','delta')]] for k,title in methods.items()],'metrics',(1,))
    s+='<p>两段实拍 LPIPS 从官方组件的 0.2375 降至 V18 的 0.1794。学生额外利用源参考与可见投影，不能据此证明一步优于两步。两段等权，按投影掩码拆分像素误差。动态可见区属于可见区。前摄和跟车的遮挡分布不同，不能用前摄均分决定哪个跟车模型最好。</p><h3>跟车没有实拍，测两套输出相差多远</h3>'
    rows=[]
    for name,v in scenes.items():
        if v['reference']=='real':continue
        q=v['quality']['hybrid']
        rows.append([labels[name],v['current'],f"{v['coverage']:.1%}",f"{q['lpips']:.4f}",*[f"{q[m]:.2f}" if q[m] is not None else '—' for m in ('observed','missing','moving')]])
    s+=table(['同尺寸','配对数','可见率','LPIPS 距离','可见差值','空洞差值','动态差值'],rows,'metrics')
    s+='<h3>同一张 RTX 3060，三种速度分开算</h3>'
    rows=[]
    for k,label in [('native','官方原生 · 832'),('base','官方组件 · 320'),('hybrid','V18 · 320')]:
        runs=[v for v in scenes.values() if k in v['timing']]
        times=[v['timing'][k] for v in runs]
        total=sum(r['seconds'] for r in times)
        n=sum(v['current' if k=='hybrid' else 'frames'] for v in runs)
        matched=sum(v['current'] for v in runs)
        rows.append([label,len(runs),n,f'{total:.2f}',f'{n/total:.2f}',f'{matched/total:.2f}',f"{median(t['first'] for t in times):.2f}",f"{max(t['peak_mib'] for t in times)/1024:.2f}"])
    s+=table(['生成阶段','组数','输出张','秒','全输出 FPS','配对张/秒','首张秒','峰值 GiB'],rows,'metrics',(2,))
    s+='<p>同尺寸预热后计时，排除加载、预投影、视频编码和显示。首张取各段中位数，显存为 PyTorch 分配峰值。配对张/秒等于保留的比较时刻数除以整段生成时间。官方仍生成中间帧，这一列不能当成其因果实时速度。</p>'
    s+='<div class="note warn">本次原生重跑在 Windows 上遇到访问冲突和内存不足，未取得完整输出。两段原生均复用台场 V15 原片及当时计时，已核对配置和种子，两个同尺寸对照与上次逐像素相同。所有同尺寸对照均为本轮重跑。</div>'
    s+='<p>上轮 62 秒四路回放使用平面几何，V18 每秒交付 2.61 张新生成画面，观测到浏览器回执 P95 为 1.32 秒。补洞预览刷新 9.59 Hz，其中每秒仅 2.38 次神经生成。六路 Pi3X 端到端速度仍未测。</p></section>'
    t,p=d['v18_ms'],d['decode_ms']
    s+='<section id="route19"><div class="eyebrow">V19　/　试验与计划</div><h2>删掉第二次解码，能省多少？</h2>'
    s+=table(['V18 毫秒','编码','去噪','解码与融合','调用墙钟'],[[title,*[f'{t[k][i]:.2f}' for k in ('encode','denoise','decode','wall')]] for i,title in enumerate(['P50','P95'])],'metrics')
    s+=f"<p>各组去掉首张，共 {d['paired_calls']} 次。前三项为 CUDA 事件，末项为主机计时。一步去噪 P50 就有 {t['denoise'][0]:.1f} 毫秒。若要每秒 10 张新图，整条路径平均每张只有 100 毫秒。</p>"
    s+='<p>同一潜变量交替执行两支。单解码保留流式 Tiny 与投影融合，只去掉独立解码与高频。双解码须逐像素复现。共享前向与分支耗时逐次相加后算分位数。</p>'
    rows=[]
    for k,title,method in [('dual','V18 双解码','hybrid'),('single','单解码试验','single')]:
        boxes=[v['quality'][method]['objects'] for v in front]
        rows.append([title,f'{p[k][0]:.2f}',*[f'{a:.2f}' for a in p[k+'_sum']],f"{avg(method,'lpips'):.4f}",f"{avg(method,'edge'):.4f}",sum(x['matched'] for x in boxes),sum(x['extra'] for x in boxes)])
    s+=table(['同潜变量','附加 ms','合计 P50','合计 P95','实拍 LPIPS','边缘 F1','匹配框','额外框'],rows,'metrics')
    s+=f"<p>合计 P50 相差 {p['dual_sum'][0]-p['single_sum'][0]:.2f} 毫秒，约为双解码的 {1-p['single_sum'][0]/p['dual_sum'][0]:.1%}。单解码在七组里的 LPIPS 均变差，保留双解码作画质对照。这是解码选择的估计收益，未验证在线服务。</p>"
    s+='<p>下表列出 V19 目标，<a href="#measured19">已测结果与第二段视频</a>紧随其后。</p>'
    s+=table(['优先级','逐项验证','建议验收条件'],[
        ['P0 · 停顿','记录队列、主机提交、去噪和回执长尾，排查 CPU 同步。','同输入复跑，保留每秒 2.61 张新图，回执 P95 目标低于 1 秒。'],
        ['P0 · 重建','抑制动态边界错误投影，保留可信白线与路沿。分开评估可见区与空洞。','上角与路面误差下降，车框匹配不减，额外框减少。'],
        ['P0 · 车辆','用速度、外观和空间歧义筛选跨相机交接。','同时报告错连与保留率，防止通过拒绝所有配对降低错连。'],
        ['P0 · PSR','固定官方两步教师，核对相同条件、真实历史、嵌套噪声和速度标签。','先验证两步合一步的速度监督。三窗 DMD 单独评估。'],
        ['P1 · 因果与漂移','不规则间隔训练，60 秒带位姿的世界坐标误差。','分开看地标漂移、视觉闪烁和漏车。'],
        ['P1 · 速度','减少条件 token 与层数，测量每层开销。','预投影先争取 5 张/秒，实机 10–20 张/秒仍为研究目标。']])
    return s+'<p>复现见 V19.md。下方保留 V17/V18 早期实验与 V16 盲评，注意区分各节的参考对象。</p></section>'
