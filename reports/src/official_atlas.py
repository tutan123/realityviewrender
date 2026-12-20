"""Standalone reader for the pinned upstream code and paper. No model imports."""
import argparse, ast, subprocess
from html import escape
from pathlib import Path

DIR=Path(__file__).resolve().parent
REV='1179cbdd0229e3dc89946d66f1fa25508086a627'
UP='https://github.com/XUjiayi777/DriveRender/blob/'+REV+'/'
PAPER='https://arxiv.org/pdf/2611.40556v3'
WEIGHTS='https://huggingface.co/jxugl777/DriveRender/tree/2bf753832547b2f66eebcdae7bf3099f6dc4fbe8'


def scan(root):
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=root)
    names=git('ls-tree','-r','--name-only',REV).decode().splitlines()
    files={}
    nodes={}
    for name in names:
        if not name.endswith(('.py','.yaml','.md','.toml','.yml','.txt')) and name!='driverender/configs/models.json':continue
        code=git('show',REV+':'+name).decode('utf-8-sig')
        files[name]=code.splitlines()
        if name.endswith('.py'):
            tree=ast.parse(code,name)
            nodes[name]=[(n.name,n.lineno,n.end_lineno) for n in ast.walk(tree)
                         if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))]
    return files,nodes


def build(root):
    files,nodes=scan(root)
    assert len(nodes)==86
    def src(path,key=''):
        name=path.split('/')[-1]
        i=next(i for i,s in enumerate(files[path],1) if key in s)
        return f'<a href="{UP}{path}#L{i}">{name} · {escape(key or "文件")} ↗</a>'
    def refs(*links):
        return '<div class="sources">'+''.join(src(*x) for x in links)+'</div>'
    def pg(page,txt):
        return f'<a href="{PAPER}#page={page}">{txt} ↗</a>'
    def table(head,rows):
        return '<div class="scroller" tabindex="0"><table class="detail"><thead><tr>'+''.join('<th>'+s+'</th>' for s in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></div>'
    body=[]
    menu=[]
    def chapter(key,label,title,content):
        no=f'{len(body)+1:02}'
        menu.append(f'<a href="#{key}">{no}　{label}</a>')
        body.append(f'<section id="{key}"><div class="eyebrow">{no}　/　{label}</div><h2>{title}</h2>{content}</section>')
    chapter('route','推理入口','先选入口，再看生成器',f"""
<p>给定已有行车记录与虚拟相机的轨迹，DriveRender 合成沿该轨迹看到的视频。训练时学习怎样利用画面里有证据的区域，推理时补全从新机位才能看到的部分。模型可能画出合理却不存在的车辆。{pg(3,'§3.1 任务定义')}</p>
<div class="row choices" id="tabs"><button data-route="0">预制跟车或环绕</button><button data-route="1">离线重建</button><button data-route="2">流式重建</button><button data-route="3">变道</button></div>
<div id="lanes"></div>
{table(['入口','已有材料','真正执行的工作'],[
('realityview.inference','示例 161 / 353 / 000 / 001 已有环绕投影','直接加载目标 K、位姿、投影、掩码。机位已固定，改 follow 需重新投影。'),
('realityview.prepare','原始与 processed 数据、相机、网格、深度及运动模型','按场景预计算深度、运动和点云投影，再由 inference 生成。'),
('realityview.streaming','相机和原数据，或完整窗口缓存','一张卡共用或分两张卡。Pi3X 产出缺失窗口，单写入端顺序通知生成器。cache-only 缺窗会失败。'),
('inference.py','Waymo 横移包，含源图与位姿','负偏移向左、正向右。可抽两幅独立参考。README 示例 14B 一步，不能等同于 1.3B 跟车。')])}
<div class="note"><b>三个容易混淆的输入。</b> 车外六台相机是重建用的观测。点云投影已经是目标视角的一段 RGB。额外参考是单独送进注意力的源图。论文的参考消融、变道样例与公开 RealityView 默认值分别回答不同问题。</div>
{refs(('inference.py',),('realityview/inference.py','def main'),('realityview/streaming/pipeline.py','def generate'),('driverender/dataset.py','def load_sample'))}""")
    chapter('geometry','多相机几何','从相机像素到有尺度的点云',f"""
<p>预处理器把数据集特有的时间戳、相机模型、位姿与雷达整理成中间文件。RealityView 对接 Argoverse 2、nuScenes、PandaSet。Waymo 有预处理与变道案例。接入新车先定义相机顺序、去畸变、时间同步和坐标系。没有通用的“任意四段 MP4 直接生成”接口。</p>
<details><summary>接入新车时先核对外参方向与点云列数</summary>
<p>下表是作者 processed 目录的约定。原始数据集文件可能采用另一种记录格式。相机 0、1、2 分别是前、左前、右前。图像按帧号与相机号排列。{src('preprocess/preprocessing.md','## Output format')}</p>
{table(['预处理数据','外参','每个激光点的 float32 列数'],[
('Waymo','原生坐标，按相机到车体','14，含原点、坐标、流与类别等'),
('nuScenes','OpenCV，每时刻相机到世界','4，激光雷达系，XYZ 与强度'),
('Argoverse 2','OpenCV，相机到车体','4，车体系，XYZ 与强度'),
('PandaSet','OpenCV，每时刻相机到世界','5，车体系，另含雷达编号')])}
</details>
{table(['顺序','运算与输出','失败时会看到什么'],[
('01　校准','将多路图像映射到对应的针孔网格，缩放内参，按曝光时刻取相机到世界位姿。','时间差和外参误差会直接变成侧车双边。'),
('02　Pi3X','常量宽 504，按 14 的倍数取高 294。带相机先验，预测深度与置信度。以已知与预测相机中心间距恢复尺度。','纯旋转没有基线，尺度函数回退 1。置信度阈值见各 YAML。'),
('03　稀疏锚点','有激光雷达且开启校正时，排除动态和断边。稳健比例先做整幅缩放，校正逆深度时限制为同连通面、距离 ≤48 像素、相对深度差 ≤25%。','远近车的轮廓跨越了两层物体，直接扩散尺度易拉花。'),
('04　反投影','Xw = R · (d K⁻¹ [u,v,1]ᵀ) + t。携带颜色和动态标签，剔除缺支持的飞点，可匹配曝光、减弱路面色偏。','同一地标跨相机颜色突变先查曝光。固定地面高度也会受坡度影响。')])}
{refs(('preprocess/cli.py','def main'),('realityview/preprocessing/cameras.py','def scene_cameras'),('realityview/preprocessing/pi3x.py','def predict'),('realityview/preprocessing/alignment.py','def knn_fit'),('realityview/preprocessing/cloud.py','def build_cloud'),('realityview/preprocessing/exposure.py','def estimate'))}
<h3>同一个配置文件，三种历史范围</h3>
{table(['路径','深度和运动','历史参与条件'],[
('论文训练数据 · 附录 C','深度对齐雷达，静动分离','当前及最多前 5 帧静态点，动态点只取当前。'),
('离线 nuScenes YAML','深度窗口 24，重叠 12，置信度 0.1，GMOS-S','默认历史为过去 10 个时刻，填大洞。causal 约束补洞来源，不能证明整段深度只看过去。'),
('公开 streaming','每个时间戳独立运行多相机 Pi3X。运动先置空，合入可见自车。','single_frame 配置，独立投影只给当前点云。保留的是生成历史和 VAE 状态。')])}
{refs(('realityview/config/nuscenes.yaml',),('realityview/config.py','if single_frame'),('realityview/streaming/reconstruction.py','class Projector'),('realityview/preprocessing/gmos.py','def motion_masks'))}""")
    chapter('warp','视角与遮挡','同一条路，为什么抬高机位会多出空洞',f"""
<p>follow 的相机固定在自车坐标，向后 7.6 m、距地 6.1 m、俯角 27°。832 × 480 画幅的焦距为 488 px，主点 (416, 240)。orbit 通过旋转插值、升高和分段绕行改变视角。将世界点乘目标位姿的逆矩阵，再按目标内参投影。原先被车挡住的路面在高处露出来了。</p>
<div class="steps"><b>当前点着色</b><b>锁住可见像素</b><b>静态点填洞</b><b>合入自车</b></div>
<p>每点分发到四个相邻像素，先确定近处深度，再按权重混色。动态权重超过总量一半时标为移动。按连通区域和直径筛洞，大洞配置 (1024, 9)，小洞 (64, 3)。先固定可填区域，按时间优先级使用静态点，只填尚未占用处。这样能保护当前证据，也会让当前错投的表面继续存在。{pg(4,'图 2、图 3 与式 2')}</p>
<p>车辆网格先光栅化出颜色、透明度、深度和阴影。只有背景缺失或车深度不超过背景深度加 0.1 m 才显示。车层有效透明度超过 0.05 的像素进入可见和运动掩码。车身已经影响了生成条件，事后叠车无法复现同一结果。</p>
{refs(('realityview/trajectory.py','def follow'),('realityview/render.py','def splat'),('realityview/render.py','def project'),('realityview/render.py','def composite'),('realityview/vehicle.py','def layer'),('realityview/prepare.py','def projection_stream'))}""")
    chapter('dit','网络内部','四类视觉信息如何一起生成新画面',f"""
<p>目标视角颜色序列用冻结的 Wan VAE 编码。每个空间方向缩小 8 倍，16 个潜通道。首帧独立，此后每 4 帧对应 1 个潜帧。图块 1 × 2 × 2，832 × 480 每潜帧共 52 × 30 = 1,560 个 token。下表按论文四流以及公开常规拼接路径描述。</p>
{table(['流','模型读入','位置与更新'],[
('H 历史','通常 3 个已生成潜帧，首窗由同次高斯采样的第二份取前三个。','历史相机项在拼接分支为零。只在跨窗后更新。'),
('Z 目标','每窗 5 个潜帧的噪声。','目标射线。采样循环唯一改写的流。'),
('G 几何','5 个点云投影潜帧和有效、运动掩码。首帧掩码补三张，以 4×8×8 打包，每种 256 通道。','与 Z 共用时间位置与目标射线。'),
('R 可选参考','源 RGB 各自独立编码为一潜帧，使用源图嵌入和对应相机。','位置 H + L + 8 + 4m，m 从 0 开始。表示参考编号。RealityView 常规入口省略该流。')])}
<p>每个图块中心沿 K⁻¹ 求单位射线 d，旋转至世界系，将 (o × d, d) 作为 Plücker 特征。历史、目标、几何、参考通过联合自注意力交流，文本经 UMT5 后通过交叉注意力注入。RoPE 区分空间和时间，目标与几何对齐。输出头只读目标位置的速度。{pg(12,'附录 B.1，式 4–8')}</p>
<p>读入 frames_pc、camera_pose.npz 与 masks.npz 时，以首张目标姿态的逆矩阵左乘所有目标和可选源位姿，使两者在同一坐标系。按实际像素数解包 alpha 和 dynamic。RealityView 统一使用黑色轿车平滑行驶的提示，旧输入附带的专用描述不会覆盖它。变道案例另读元数据。{src('realityview/__init__.py','PROMPT =')}　{src('driverender/dataset.py','def inspect_input')}</p>
<p>1.3B 的宽度 1536、30 层、12 头、FFN 8960。14B 为 5120、40 层、40 头、FFN 13824。无参考满窗 20,280 个视觉 token，加两张参考后 23,400 个。末层保留全部键和值，仅算目标查询。</p>
{refs(('driverender/configs/model_configs.py',),('driverender/pipelines/wan_video_driverender.py','def pack_masks'),('driverender/utils/geometry/camera.py','def get_plucker'),('driverender/models/wan_video_dit.py','def prepare_window'),('driverender/models/wan_video_dit.py','def denoise'),('driverender/models/latent_encoder.py','class LatentEncoder'))}""")
    chapter('clock','窗口与采样','首窗 17 帧，下一窗为什么变成 20 帧',f"""
<p>首个潜帧只解一张，后续每个解四张。满窗长度 5，因此首窗 1 + 4 × 4 = 17，此后 5 × 4 = 20。窗口内联合生成。目标姿态取每组末帧，首窗为下标 0、4、8、12、16。下窗接 20、24、28、32、36。整个窗口可以看到它的后半段。</p>
<div class="panel"><div class="row"><label>输入帧数 <input type="number" id="length" min="1" max="600" value="37"></label><label>条件 <select id="mode"><option>无参考 · Euler</option><option>有源图 · 不补满窗</option></select></label></div>
<div id="strip"></div><p id="result" aria-live="polite"></p><small>从第 1 帧编号，设两步推理。只计算网络调用及潜帧槽位，不预测秒数。</small></div>
<p>无参考 Euler 用尾张和其相机、掩码重复补齐整窗，减轻短尾色偏。只解码有贡献的组，再裁回原长度。带源图的常规分支用独立随机数从窗口中抽至多 2 张并排序。窗口结束直接留下最后 3 个生成潜帧，同时保持投影编码和成片解码各自的缓存。</p>
<div class="note"><b>视频文件的 10 FPS 表示播放速度。</b> 官方流式示例把结果按每秒 10 张写入临时视频，待生成与重建成功后再发布文件。若按 10 Hz 现场采集，首窗 17 帧仅收集就要等约 1.6 秒，另计推理、编码与显示。{src('realityview/streaming/pipeline.py','fps=10')}</div>
<h3>两种采样器都可能读到 “DMD” 这个词</h3>
<p>每窗按传入种子重建 CPU 随机数生成器，从 FP32 转模型精度。变换 σ = 5s / (1 + 4s)，时刻为 1000σ。两步时 σ 走 1 → 5/6 → 0。Euler 用 z 加上速度乘 σ 变化量。dmd 采样先估干净终点 z − σv，非末步再混入新抽取的噪声。该路径的发生器单独用同种子初始化。一步时没有中间重加噪。</p>
<div class="note warn"><b>训练与部署分开读。</b> 采样器选择不会训练模型。按配置，1.3B 使用 Euler，14B 使用 dmd。不能从这个名字反推哪组权重训练时经历了何种蒸馏，也不能用改 steps 代替蒸馏。</div>
{refs(('driverender/rollout.py','def window_plan'),('driverender/rollout.py','def generate_windows'),('driverender/diffusion/flow_match.py','def step'),('driverender/configs/models.json',),('driverender/pipelines/wan_video_driverender.py','def forward'))}""")
    chapter('train','训练与蒸馏','DMD 出现在训练的最后一段',f"""
<p>下面复原论文所述训练。原始训练脚本、完整双向教师、训练状态与全部配对样本未随当前推理仓库提供。主文 §3.3–3.4 与附录 B、C 讲解粒度不同。{pg(5,'方法')}　{pg(13,'式 9–10')}　{pg(14,'超参数')}</p>
{table(['阶段','输入与目标','训练细节'],[
('数据','Waymo 798 段 × 5 路，nuScenes 700 段、PandaSet 97 段各 6 路。横移 ±1 至 ±4 m 后反投回原视角，或前三摄跨相机监督。','原 RGB 为标签。Qwen3-VL-8B-Instruct 长短描述随机取一，增强后 78,876 段。'),
('监督预训练','3 个连续窗口，单窗 5 个目标、3 个历史潜帧、2 张参考。真实历史，平均流匹配损失。冻结文本与 VAE。','AdamW，学习率 1e−5，权重衰减 0.01。672×384 训练 20k 步，再 832×480 训练 10k。'),
('条件扰动','文本、点云、相机各以 0.2 概率独立丢弃，两张参考一起丢弃概率 0.15。','首窗复制首帧，0.8 概率换噪声。点云潜变量有一半机会按 0.1 系数混噪。'),
('联合引导','冻结教师算全条件、去文本、去几何三支。去条件两支按 2 与 1.5 比例加权，再叠加各自与全条件的速度差。','学生拟合合成速度，三次求值压成一次。800 步，学习率 5e−6。'),
('PSR 逐级减步','32 → 16 → 8 → 4 → 2 → 1。前一阶段冻结为教师，相同场景、真实历史、嵌套噪声区间。两次更新的总位移除以噪声跨度做速度标签。','附录 C 明写到 4 步的各阶段 1,000 步，学习率 5e−6。附录 B 给出完整减步链。不要自行补齐最后两级的训练日志。'),
('滚动蒸馏','学生用自行生成的历史向后滚动，抽取连续三窗共 15 个潜帧。带投影、参考和之前的生成历史，双向教师和辅助网络共同看整段。','400 步，AdamW，学习率 2e−6。辅助先热身 200 步，此后每更新一次生成器，更新辅助 5 次。')])}
<h3>分布匹配蒸馏到底优化了什么</h3>
<div class="panel dark">g = (辅助网络的干净估计 − 教师的干净估计) / mean |学生样本 − 教师的干净估计|<br>更新标签 = stop_gradient(学生样本 − g)</div>
<p>同一学生片段加噪后交给两个网络。教师提供目标分布方向，辅助网络用已经切断梯度的学生生成样本做流匹配，估计当前学生分布。学生对上式的固定标签做均方误差更新。跨窗历史切断梯度，同次滚动共享随机退出步，只保留监督窗退出步的梯度。它关心片段分布，不保证每个像素更接近对应录像。</p>
{table(['WOD 17 个困难场景 · 表 5','114 帧 FVD ↓','190 帧 FVD ↓','190 帧 NTA ↑'],[
('CD 初始化 + 联合 DMD','684.49','523.42','0.471'),('仅 PSR','656.08','528.63','0.470'),('仅前缀做联合 DMD','619.80','489.12','0.477'),('扩展采样但逐窗监督','601.44','461.13','0.473'),('扩展采样并三窗联合','595.76','420.15','0.478')])}
<p>只能在这些横移 3–4 m 的测试条件下比较。逐窗组在 114 帧的 NTA 为 0.415，低于仅 PSR 的 0.418。论文自身也有指标分歧。不能据此承诺单窗小适配器同样改善。{pg(8,'图 6–7 与表 4–5')}</p>""")
    chapter('eval','验证与速度','如何读出一条有意义的性能结论',f"""
<p>{pg(7,'表 2')} 在 H20 上生成 WOD 的 121 帧，排除 VAE 编解码。这里的等效速度为帧数除以论文时间，每窗口网络调用次数包含引导分支。没有计入从车辆采集到用户看到画面的完整等待。</p>
{table(['模型 · 步数','耗时','等效帧 / 秒','FID ↓','FVD ↓'],[(m,str(t)+' s',f'{121/t:.2f}',a,b) for m,t,a,b in [('1.3B × 1',14.35,25.16,222.01),('1.3B × 2',25.,16.84,159.86),('1.3B × 4',46.74,15.78,147.46),('14B × 1',70.71,23.72,219.28),('14B × 2',137.37,18.61,183.70),('14B × 4',269.94,14.88,135.89)]])}
<h3>要验证什么，就找相应的证据</h3>
{table(['问题','作者的证据','边界'],[
('整段视频像不像真实驾驶',pg(6,'表 1，WOD 短、长横移')+'。表 4 参考开启后 FVD 从 669.03 降至 377.57。','FID 和 FVD 看图像及视频分布。没有逐个核对旁车身份。'),
('相机是否沿目标轨迹移动',pg(14,'表 S1 相机误差')+'，另见 '+pg(15,'表 S2–S4，步数、XLD 和长序列')+'。','相机轨迹和单个三维路标的累计漂移是两种测量。'),
('能否保持一分钟',pg(7,'表 3 用 14B 评 55 秒')+'，'+pg(20,'图 S4 展示 60 秒样例')+'。','55 秒为序列长度。不能推导实时延迟，也不能外推到 3060。'),
('引导与细节',pg(16,'表 S5 权重消融')+'，'+pg(17,'附图里的道路、树影、标线与车辆')+'。','单帧看着锐利也可能有几何错误。'),
('仓库 evaluate 测什么','每个有足够点的视角预留约 1/5 静态激光锚点，拟合后计算平均绝对相对深度误差。','该脚本不计算完整论文的视频指标。')])}
<h3>哪些成本可以被缓存隐藏</h3><p>文本 K/V 按片复用，历史、点云和参考嵌入按窗准备，VAE 维护独立的编码与解码状态。预制输入或完整投影缓存可预取下一窗。投影缓存命中时可跳过 Pi3X。原地替换数据、权重后应换缓存目录。冷启动、热回放和新录入要分开计时。</p>
<p>可用 SDPA 或 FlashAttention、融合 RoPE、torch.compile、CUDA Graphs。短片可关掉编译和图捕获以减少启动成本。默认 Wan。可只换 LightVAE 解码或同时换编码，作者提醒可能损失细节。图捕获优化重复计算，无法消除等待未来观测的时间。</p>
{refs(('realityview/evaluate.py','def compare'),('driverender/acceleration.py','def configure_dit'),('driverender/inference_cache.py','class PointCache'),('realityview/streaming/cache.py','def read_window'),('driverender/loading.py','def load_vae'))}""")
    chapter('repro','公开边界','能直接复现到哪一步',f"""
<p>核对时间为 2026-12-19。<a href="{UP}README.md">作者说明</a> 标注 RealityView 尚处预览阶段，训练与数据构建工具计划后续发布。<a href="{WEIGHTS}">HF 权重快照</a> 与配置有效选项要分开看。代码许可、模型、网格和数据使用条款分别核对。</p>
{table(['型号','论文表 2','配置登记','核验时的 HF 文件'],[('1.3B','1 / 2 / 4','Euler · 2 / 4','只有 2 步。旧本机另存 4 步文件。'),('14B','1 / 2 / 4','dmd · 1 / 2 / 4','1 / 2 / 4 步')])}
<p>在作者仓库根目录，准备 BF16 环境、1.3B 两步、共享 Wan VAE、UMT5 和分词器后，可先跑预制环绕场景。这是上游命令示例。若从原始数据重建，另外需要数据集 SDK、标定、Pi3X、车模和所选预处理依赖。</p>
<pre>python scripts/check_environment.py
python -m realityview.inference --config realityview/config/examples.yaml --scene 161 --model 1.3b --steps 2</pre>
<p>检查输出目录里的 generated.mp4 和 run.json。记录真实帧数、种子、模型、步数、机位、设备、是否命中缓存和预热次数。若只想检查排程，可在流式命令加 --dry-run。{pg(1,'论文 v3 原文')}　<a href="{UP}preprocess/preprocessing.md">数据准备 ↗</a>　<a href="{UP}THIRD_PARTY_NOTICES.md">第三方资源 ↗</a></p>""")
    listing=[]
    for file,items in nodes.items():
        if not files[file]:
            listing.append(f'<p class="entry"><a href="{UP}{file}">{file}</a> · 包标记</p>')
            continue
        parts=' '.join(f'<a href="{UP}{file}#L{i}-L{j}">{escape(k)} · {i}</a>' for k,i,j in sorted(items,key=lambda x:x[1]))
        listing.append(f'<details class="entry"><summary>{file}　·　{len(files[file])} 行</summary><a href="{UP}{file}">查看文件 ↗</a><div class="sources">{parts}</div></details>')
    chapter('source','源码索引','从一个函数回到原始实现',f"""<p>按 Git 树读取 {REV[:7]} 的全部 {len(nodes)} 个 Python 文件，解析出 {sum(map(len,nodes.values()))} 个类、函数及方法，包含测试和数据适配器。点击符号可查看其源码范围。这里记录静态阅读覆盖范围，不代表每条 GPU 路径均已执行。该提交相对 5606c4d 仅删去 README 的四行。</p><label>按路径或符号搜索 <input id="search" placeholder="例如 knn_fit"></label> <span id="matches"></span><div id="files">{''.join(listing)}</div>""")
    css=(DIR/'base.css').read_text(encoding='utf-8-sig')
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>从行车记录到虚拟跟车 · DriveRender 技术链路</title>
<style>"""+css+"""
#watchV20{background:#7deac8;color:#092629;border-color:transparent;cursor:pointer}
#v20player{width:min(95vw,1080px);padding:16px 20px 20px;border:0;border-radius:12px;background:#f5f7f3;color:#12272c;max-height:94vh;overflow:auto}
#v20player::backdrop{background:rgba(4,21,26,.82)}
#v20player .title{justify-content:space-between;margin-bottom:12px}
#v20player .row button{font-size:15px;border:1px solid #97b8b1;border-radius:6px;background:white;padding:6px 11px;color:#143b40;cursor:pointer}
#v20player button[aria-pressed=true]{background:#006e60;color:white}
#v20player video{display:block;max-height:62vh;width:100%;background:#09181e;border-radius:6px}
#v20player [hidden]{display:none}
#v20caption,#v20error{margin:12px 0;font-size:15px}
#v20player code{overflow-wrap:anywhere}
#v20player .foot{margin-top:12px;font-size:14px}
@media(max-width:650px){#v20player{padding:12px}#v20player .row{gap:6px}#v20player .row button{font-size:14px}}
.steps,#strip{display:flex;flex-wrap:wrap;gap:6px;margin:20px 0}.steps b,#strip b{flex:1 0 112px;background:#d9eee6;border-top:3px solid #147164;padding:12px;font-size:.9em}.steps b:last-child,#strip b:last-child{background:#f6e6d2;border-color:#ad5628}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#18363e;color:#e6f8f5;padding:18px;border-radius:10px}input,select{max-width:100%;padding:6px;border:1px solid #89a9a5;border-radius:6px}#length{width:90px}.entry,.sources a{overflow-wrap:anywhere} .entry summary{font-size:.97em}.choices{margin-top:22px}#lanes{min-height:85px}header svg{width:100%;max-height:340px}#files{margin-top:18px}.entry[hidden]{display:none!important} .row label{min-width:0}section{overflow-wrap:anywhere} @media(max-width:650px){.wrap{padding-inline:16px}.bar button{padding:4px 6px}.bar a{font-size:14px}}</style>
<body><nav class="bar"><div class="wrap"><a href="#top">DriveRender　/　11</a><span>源码导读　·　1179cbd</span><div class="row"><button id="font">大字阅读</button><button id="print">打印</button></div><i id="progress"></i></div></nav>
<header id="top"><div class="wrap"><div><div class="eyebrow">TECHNICAL ATLAS　/　论文 V3　·　官方实现</div><h1>从行车记录<br>到<em>虚拟跟车</em></h1><p>沿一张投影图走进 DriveRender。先看模型有哪些现场证据，再看它如何补洞，以及怎样把生成步骤压缩到一两步。</p><div class="row"><span class="badge">9 个章节</span><span class="badge">86 个源码文件</span><button class="badge" id="watchV20" type="button" aria-haspopup="dialog">看 V20 效果视频 ▶</button><a class="badge" href="09-base.html#v21">V21 与官方对照 ↗</a><a class="badge" href="02-progress.html#v21">项目进展与 V21 视频 ↗</a></div></div>
<figure><svg viewBox="0 0 450 278" role="img" aria-label="观测转为点云，再投影到虚拟机位。目标、几何和历史进入视频模型"><rect width="450" height="278" rx="16" fill="#17373f"/>
<g fill="#cbefe7" font-size="14"><text x="20" y="32">01　多视角观测</text><text x="268" y="32">02　彩色点云</text><text x="255" y="254">03　目标视角投影</text><text x="20" y="254">04　新视角视频</text></g>
<g stroke="#7deac8" fill="none" stroke-width="2"><path d="M116 84H244l-10 -7m10 7-10 7M333 118v32l-7 -9m7 9 7-9M257 196H139l10 -7m-10 7 10 7"/>
<path d="M24 53h78v45H24zM36 62h78v45H36zM48 71h78v45H48z" fill="#19554e"/>
<path d="M57 108l22-26 19 16 11-9 12 18" stroke="#eabe84"/>
</g><g fill="#7ee4c5">"""+''.join(f'<circle cx="{282+(j%8)*14+(j//8%2)*5}" cy="{53+(j//8)*12+j%3*3}" r="{2+j%2}"/>' for j in range(40) if j%5)+"""</g>
<g fill="#e6b77d"><path d="M262 227l58-62h15l-35 62zM395 227l-50-62h-7l16 62z"/><rect x="23" y="162" width="98" height="64" rx="6" fill="#26545d"/><path d="M28 221l39-49h13l37 49z" fill="#91c3b6"/><path stroke="#fff" stroke-width="2" d="M73 175v12m0 10v19"/><path d="M59 192l6-6h15l7 6v12H59z"/></g></svg><figcaption>网络还会读取历史和文本，源参考随入口而变。</figcaption></figure></div></header>
<div class="wrap layout"><aside>"""+''.join(menu)+"""</aside><main>"""+''.join(body)+"""<footer>独立技术导读 · 仅用于研究与离线回放　<a href="#top">返回顶部 ↑</a></footer></main></div>
<dialog id="v20player" aria-labelledby="v20title">
<div class="row title"><strong id="v20title">V20 · 本机实验视频</strong><button id="closeV20" type="button">关闭 ×</button></div>
<div class="row" aria-label="选择视频">
<button data-film="closed">01　连续生成</button>
<button data-film="compare">02　旁车与条件</button>
<button data-film="psr">04　PSR 一步</button>
</div>
<p id="v20caption" aria-live="polite"></p>
<video id="v20clip" controls muted playsinline preload="auto" hidden></video>
<p id="v20error" role="status" hidden></p>
<div class="row foot"><a href="09-base.html#v20">查看 V20 实验报告 ↗</a>
<a id="v20long" hidden>打开本机影像版 ↗</a>
<span>此处展示本项目实验，视频来自本机 output/v20 目录。</span></div>
</dialog>
<script>
const $=id=>document.getElementById(id);
const dialog=$('v20player'), clip=$('v20clip'), longReport=$('v20long');
const films={
 closed:'22.2 秒 · 看右下角的 PSR 一步。开头是品川跟车，7.4 秒切到白天前摄，14.8 秒切到夜间。',
 compare:'29.6 秒 · 先看右侧白车。7.4 秒切换历史，14.8 秒切换编解码，22.2 秒切换条件采样。',
 psr:'16 秒 · 前 17 帧使用实拍历史。左上实拍，右上两步，左下直接一步，右下 PSR 一步。'
};
function showFilm(key){
 if(!Object.hasOwn(films,key))return;
 if(!dialog.open)dialog.showModal();
 dialog.querySelectorAll('[data-film]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.film===key)));
 $('v20caption').textContent=films[key];
 $('v20error').hidden=true;
 longReport.hidden=true;
 clip.hidden=true;
 clip.pause();
 clip.onloadedmetadata=()=>{
   clip.hidden=false;
   longReport.href='../output/audit/index.html#v20-'+key;
   longReport.hidden=false;
 };
 clip.onerror=()=>{
   clip.hidden=true;
   $('v20error').textContent='无法读取本机 output/v20/'+key+'.mp4。公开仓库不附带这些录像。请查看下方实验报告，或用已生成的本机影像版离线播放。';
   $('v20error').hidden=false;
 };
 clip.src='../output/v20/'+key+'.mp4';
}
$('watchV20').onclick=()=>showFilm('closed');
$('closeV20').onclick=()=>dialog.close();
dialog.onclose=()=>{
 clip.pause();
 if(location.hash.startsWith('#watch-v20-'))history.replaceState(null,'',location.href.split('#')[0]);
};
dialog.querySelectorAll('[data-film]').forEach(b=>b.onclick=()=>showFilm(b.dataset.film));
function openLinkedFilm(){if(location.hash.startsWith('#watch-v20-'))showFilm(location.hash.slice('#watch-v20-'.length))}
addEventListener('hashchange',openLinkedFilm);
openLinkedFilm();
$('font').onclick=()=>{$('font').textContent=document.body.classList.toggle('large')?'标准字号':'大字阅读'};
$('print').onclick=()=>window.print();
const routes=[['预制投影','Wan 编码','两步生成','写入视频'],['标定和深度','动态分割','静态补洞','预制目录'],['同步多路','单时刻重建','窗口缓存','按序生成'],['横移投影','采样源图','带参考渲染','写入视频']];
document.querySelectorAll('[data-route]').forEach(b=>b.onclick=()=>{document.querySelectorAll('[data-route]').forEach(t=>{t.classList.toggle('on',t===b);t.setAttribute('aria-pressed',t===b)});$('lanes').innerHTML='<div class="steps">'+routes[b.dataset.route].map(t=>'<b>'+t+'</b>').join('')+'</div>'});$('tabs').firstChild.click();
function update(){
 const n=Math.max(1,Math.min(600,Math.trunc(+$('length').value))),l=Math.ceil((n+3)/4),w=Math.ceil(l/5),p=($('mode').selectedIndex?l:w*5)*4-3;
 $('strip').innerHTML=Array.from({length:w},(_,i)=>'<b>窗 '+(i+1)+'<br>'+(i?20*i-2:1)+' – '+Math.min(n,20*i+17)+' 帧</b>').join('');
 $('result').textContent=n+' 帧对应 '+l+' 个有效潜帧，'+w+' 窗共 '+2*w+' 次去噪调用。输入补 '+(p-n)+' 张，输出保留 '+n+' 张。';
}
$('length').oninput=$('mode').onchange=update;update();
function search(){let n=0;const term=$('search').value.trim().toLowerCase();document.querySelectorAll('.entry').forEach(el=>{el.hidden=!el.textContent.toLowerCase().includes(term);if(!el.hidden)n++});$('matches').textContent=n+' 个文件'}
$('search').oninput=search;search();
function scrollUI(){let a;document.querySelectorAll('aside a').forEach(e=>{e.classList.remove('active');if(document.querySelector(e.hash).getBoundingClientRect().top<126)a=e});if(a)a.classList.add('active');$('progress').style.width=100*scrollY/Math.max(1,document.documentElement.scrollHeight-innerHeight)+'%'}
addEventListener('scroll',scrollUI);scrollUI()
</script></body></html>"""
    dest=DIR.parent/'11-official.html'
    dest.write_text(html,encoding='utf8',newline='\n')
    print(dest,dest.stat().st_size)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--official',type=Path,required=True)
    build(p.parse_args().official)
