"""Build the V15 offline inspection page next to the local videos. No network requests."""
from pathlib import Path

ROOT=Path('output/v15')
FILMS=[
    ('quality','原权重与解码','第一排是旧图的空提示两步、V10 一步、V10 同一潜变量改用完整 Wan 解码。第二排固定黑车提示，依次为原始两步、原始权重一步和两步加输入参考。'),
    ('steps','学生跑两步','上排 V10，下排 V13。左侧是已训练的一步，中间直接改两步，右侧由原模型负责第二步。观察斑马线、路沿和画面下方的色块。'),
    ('aligned','统一作者推理','三列分别是原始、V10、V13 权重。固定完整 Wan、全条件、空提示，无额外参考。上排一步，下排两步。'),
    ('geometry','六路新视角','左边是六路加激光雷达投影，黑色空洞交给模型补全。右边是作者的跟车视角与黑车提示。机位不同，不能用它判断原图清晰度的提升。'),
    ('follow','缩图与提示词','同一机位和六路几何。左侧直接缩图，中间只平均有效颜色，右侧继续使用有效颜色并换上作者的黑车提示。'),
    ('additional','另外两段跟车','日本 4651 和 1987 的跟车回放。左侧为空提示，右侧为黑车提示。两段曾用于其他视角测试，不能作为全新盲测。'),
    ('front','留出前摄','左上是留出的真实前摄。右边与下排沿用第一组的列序。评估看车道、边线、灯杆和遮挡，跟车镜头没有直接实拍真值。'),
]


def build(root=ROOT):
    films=[x for x in FILMS if (root/(x[0]+'.mp4')).is_file()]
    if not films:raise FileNotFoundError('Render local comparisons with media_v15.py first')
    cards='\n'.join(f'<button data-src="{key}" data-caption="{caption}">{title}</button>'
                    for key,title,caption in films)
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DriveRender · V15 逐帧检查</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#08151b;color:#e9f4f5;font:17px/1.65 system-ui,"Microsoft Yahei",sans-serif}
main{max-width:1270px;padding:26px 4vw 45px;margin:auto}small{color:#84ddc6;letter-spacing:.15em}
h1{font-size:clamp(24px,4vw,38px);line-height:1.2;margin:.45em 0 .65em}nav,section{display:flex;gap:7px;flex-wrap:wrap;align-items:center}
button,a{font:inherit;color:#c2dce2;border:1px solid #2d4954;border-radius:7px;background:#142830;cursor:pointer;padding:6px 13px;text-decoration:none}
button:hover,button[aria-pressed=true]{color:#062821;border-color:#8ae9d0;background:#8ae9d0}p{color:#bdd2d8;margin:14px 0}
video{width:100%;max-height:66vh;display:block;background:black;border-radius:8px}section{margin-top:14px}output{margin-left:auto;font-variant-numeric:tabular-nums}
footer{margin-top:22px;font-size:14px;color:#8eb1ba}a{display:inline-block}input{width:100%;accent-color:#8ae9d0}
</style><main><small>DRIVERENDER　 /　V15　 /　TOKYO</small><h1>一步、两步与空间重建</h1>
<nav>CARDS</nav><p id="caption"></p>
<video muted playsinline controls preload="metadata"></video>
<input id="scrub" aria-label="逐帧定位" type="range" min="0" max="110" value="19">
<section><button id="prev">← 上一帧</button><button id="next">下一帧 →</button>
<button id="reset">定位第 20 帧</button><a id="still" target="_blank">打开这组的第 20 帧</a>
<output></output></section><footer>左右键逐帧看，切换组别保留位置。时间轴为 10 FPS 的回放速度。视频和图片仅在本地读取。</footer>
<script>
const video=document.querySelector('video'),scrub=document.querySelector('#scrub'),buttons=Array.from(document.querySelectorAll('nav button'));
let index=19,count=111,names=[];
function show(i){index=Math.max(0,Math.min(count-1,i));scrub.value=index;
document.querySelector('output').value=(names[Math.floor(index/37)]||'')+'　'+(index%37+1)+' / 37'}
function jump(i){video.pause();show(i);if(video.readyState>0)video.currentTime=(index+.25)/10}
buttons.forEach(b=>b.onclick=()=>{let frame=index;video.pause();let src=b.dataset.src;
names=src==='additional'?['日本 4651','日本 1987']:['台场 15367','品川 1341','涩谷 2144'];
buttons.forEach(x=>x.setAttribute('aria-pressed',String(x===b)));
document.querySelector('#caption').textContent=b.dataset.caption;document.querySelector('#still').href=src+'20.jpg';
video.onloadedmetadata=()=>{count=Math.round(video.duration*10);scrub.max=count-1;jump(frame)};
video.src=src+'.mp4';video.poster=src+'20.jpg'});
video.ontimeupdate=()=>{if(!video.paused)show(Math.floor(video.currentTime*10))};
document.querySelector('#prev').onclick=()=>jump(index-1);document.querySelector('#next').onclick=()=>jump(index+1);
document.querySelector('#reset').onclick=()=>jump(19);scrub.oninput=()=>jump(Number(scrub.value));
document.onkeydown=e=>{if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();jump(index+(e.key==='ArrowLeft'?-1:1))}};
buttons[0].click();
</script></main></html>"""
    (root/'index.html').write_text(page.replace('CARDS',cards),encoding='utf8')


if __name__=='__main__':build()
