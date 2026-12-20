"""Follow-up to the official comparison. The two V19 experiments have different inputs."""
from statistics import mean


def evidence(private,root,read,uri,table):
    def bench(key):return read(root/'benchmarks'/(key+'.json'))
    psr=bench('psr19')
    a=bench('official18')['scenes']
    b=bench('gated19')
    tracker=bench('v19-tracks')
    s='<section id="measured19"><div class="eyebrow">V19　/　已运行的试验</div><h2>训练一步、修复局部、跟踪和速度</h2>'
    if private:
        src=uri((root/'output/v19/compare.mp4').read_bytes(),'video/mp4')
        s+=f'<div class="panel dark"><video style="width:100%" controls muted playsinline preload="metadata" src="{src}"></video><small>0–8 秒看同条件 PSR，8–30 秒看独立的在线学生融合试验。两组右下角的算法不同。回放为 5 张/秒。</small></div>'
    s+='<h3>01　固定官方条件，两步能教会一步吗？</h3><p>先隔离采样步数。用官方 1.3B 两步权重、固定提示、完整 Wan、源参考以及实拍前 17 帧末三个潜变量作为历史。目标是后 20 帧。学生与教师共享第一步输入，教师走 1 → 5/6 → 0，学生直接 1 → 0。用两步总位移除以噪声跨度，得到一步速度标签。</p>'
    rows=[]
    for name,r in psr.items():
        for code,label in [('teacher','两步教师'),('raw','直接一步'),('psr','PSR 一步')]:
            rows.append([name,label,f"{r[code]['mse']:.5f}",f"{r[code]['mae']:.2f}"])
    s+=table(['留出前摄','同条件分支','终点 MSE ↓','对实拍 MAE ↓'],rows,'metrics',(2,5))
    s+='<p>三段训练行程，每条只用一个续窗，冻结主干，岭回归拟合末层速度残差。两条留出行程分别比较。前 17 帧的实拍也用于预热解码器。以上只验证 2 → 1 的最后一级，未运行整条减步链或 DMD。跟车没有真实历史，窗口中另有后续观测。不能将这个读出层直接装入当前因果学生，也不能与上文 10 个抽样时刻的分数横比。</p>'
    s+='<h3>02　哪些地方应该少补纹理？</h3><p>V18 在空洞里仍给独立解码的高频较大权重。新分支在无投影处保留 35% 的高频差值，动态轮廓处降低混合，静态密集区域最多混入 62% 的原始投影。没有改点云或重新标定。</p>'
    rows=[]
    for key,label in [('base','官方组件'),('hybrid','V18'),('single','单解码'),('gated','V19 局部调节')]:
        samples=[(b['quality'][name] if key=='gated' else v['quality'][key]) for name,v in a.items() if v['reference']=='real']
        rows.append([label,*[f'{mean(x[m] for x in samples):.4f}' for m in ('lpips','edge','corners','observed','missing','moving','delta')],*[sum(x['objects'][m] for x in samples) for m in ('matched','extra')]])
    s+=table(['20 个时刻','LPIPS ↓','边缘 ↑','上角 ↓','可见 ↓','空洞 ↓','运动 ↓','时差 ↓','匹配 ↑','额外 ↓'],rows,'metrics',(3,))
    s+='<p>这两段里，额外框 18 → 15，匹配 45 → 48。空洞误差从 36.58 降至 35.56，仍高于官方的 32.54。运动区从 28.09 升到 28.34，五组跟车的 LPIPS 都离官方更远。V19 适合作为前摄候选，跟车暂时保留双解码。V19 生成调用中位数 253 毫秒，未计投影和显示。</p>'
    s+='<h3>03　同一辆车跨摄像头后，身份还能保住吗？</h3><p>nuScenes 0103、0916、0655 共 122 个关键帧。0655 用过扩散训练。三条路线都用于选型，非全新测试。聚类与关联只看检测、激光雷达表面位置和外观。标注只在结束后评分，跟踪没有接管生成像素。</p>'
    rows=[]
    for k,title in [('shared','V18 宽松'),('strict','V18 严格'),('geometry','V19 运动与高度'),('appearance','加外观'),('conservative','加大外观权重')]:
        def count(m):return sum(row[k][m] for row in tracker.values())
        rows.append([title,f"{count('kept')} / {count('adjacent')}",f"{count('retained')} / {count('changes')}",f"{count('wrong_links')} / {count('linked')}",f"{count('wrong_links')/count('linked'):.2%}",f"{count('merged')} / {count('simultaneous')}"])
    s+=table(['方法','相邻保持','交接保持','错连 / 已关联','错连比例','同时同车合并'],rows,'metrics')
    s+='<p>对宽松基线，新几何关联多保住 6 次交接并少错连 63 次。与严格基线相比，保住的交接多 21 次，但错连也多 7 次。加大外观权重没有全面改善。保留严格基线用于高风险区域，下一轮在新行程测试歧义拒绝。</p>'
    s+='<h3>04　长停顿复测</h3><p>缓存相同布局的旋转位置编码和稀疏索引，保留实时相机射线。关闭逐次打印潜变量标准差，继续检查非有限值。视频采集中断后重建解码缓存。七组 110 张 V18 复测，缓存前后最大通道差为 '+str(max(b['checks'].values()))+'。</p>'
    live=bench('live19')
    old=bench('v17')['hybrid']
    rows=[]
    for label,r in [('旧回放',old),('本次回放',live)]:
        rows.append([label,r['samples'],r['generated'],r['superseded'],f"{r['generation_hz']:.2f}",f"{r['model_ms']['denoise'][1]:.0f}",f"{r['display_ms']['p95']:.0f}",f"{r['display_ms']['max']:.0f}"])
    s+=table(['四路 62 秒','输入','生成','被替换','新图/秒','去噪 P95 ms','回执 P95 ms','回执最慢 ms'],rows,'metrics')
    s+=f"""<p>这两次均用 V18 融合，保持画质路径一致。本次有 {live['denoise_over_1s']} 次去噪超过 1 秒。去噪函数内提交阶段 P95 为 {live['submit_ms']['p95']:.1f} ms，提交后等待有限性检查为 {live['sync_ms']['p95']:.1f} ms。提交也可能被驱动阻塞。两次回放的系统负载不同，未做系统级追踪，不能归因于某一项优化。</p>"""
    s+='<div class="note">本次 211 张都经过神经生成，未用预览补帧。第 29 → 30 个输入索引之间原录像时间戳相隔 1.194 秒，恰好对应最长 1.283 秒显示间隔。去噪最慢 245 ms。此次没有复现旧版的秒级去噪停顿，仍存在输入断档，尚未达到 10 FPS。</div>'
    return s+'</section>'
