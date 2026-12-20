"""Prepare the public sample clips only. Cached outputs stay out of Git."""
from pathlib import Path
import base64
import hashlib
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT/'tmp'/'report-clips'
# Clip, still frame, caption, cue positions (seconds). No dashcam or local output inputs.
MEDIA = {
    'v7-handoff': (4.2, 'V7 · 上排是生成画面，下排是几何投影。看旁车在前摄与 B 柱镜头之间的交接。', (0, 3.7, 4.8)),
    'v8-compare': (7.4, 'V8 · 前半段比较近车和路边，后半段看两步、跳步与输出层拟合。', (0, 5.7, 8.5)),
    'v3-scale': (2.8, 'V3 · 对比车速校正前后的黄线和银车轮廓。', (0, 2.8, 4.8)),
    'v4-rolling': (12, 'V4 · 左边固定尺度，右边逐段更新。观察交界处和左侧白车。', (0, 10, 20, 30)),
    'v5-da3': (2.8, 'V5 · DA3 跟车成片。白色自车为程序绘制，评估时看旁车和车道。', (0, 2.8, 4.8)),
    'v5-corners': (2.8, 'V5 · 左侧旧版，右侧修复版。下排放大画面上方两个角。', (0, 2.8, 4.8)),
    'v5-depth': (2.8, 'V5 · 前摄观测、MoGe-3 覆盖范围和两种深度。橙色为 VDA 补充区域。', (0, 2.8, 4.8)),
    'v5-models': (2.8, 'V5 · 固定运镜和随机种子，左边 DA3，右边 MoGe-3。', (0, 2.8, 4.8)),
    'v5-moge': (2.8, 'V5 · MoGe-3 跟车成片。留意路牌和车辆边缘。', (0, 2.8, 4.8)),
    'v5-hybrid-compare': (2.8, 'V5.1 · 对比原始 DA3 与只在静态边缘融合 MoGe-3 的版本。', (0, 2.8, 4.8)),
    'v6-speed': (4.8, 'V6 · 640 × 368。右上是两步优化版，左下是几何减半的失败案例，右下直接跳步。', (0, 2.8, 4.8)),
    'v6-window': (4.8, 'V6 · 320 × 192。左下达到 28.07 FPS，却丢失近车。右下缩窗后出现彩色碎块。', (0, 2.8, 4.8)),
}


def prepare(stem):
    cue = MEDIA[stem][0]
    source = ROOT / 'examples' / (stem+'.mp4')
    CACHE.mkdir(parents=True, exist_ok=True)
    args = ['-an','-map_metadata','-1','-c:v','libx264','-threads','5','-preset','medium',
            '-crf','24','-pix_fmt','yuv420p','-g','20','-movflags','+faststart']
    key = hashlib.sha256(source.read_bytes()+str((args,cue)).encode()).hexdigest()[:10]
    movie = CACHE / f'{stem}-{key}.mp4'
    poster = movie.with_suffix('.jpg')
    for path, options in [(movie,args),(poster,['-ss',str(cue),'-frames:v','1','-q:v','3'])]:
        if not path.exists():
            part=path.with_suffix('.part'+path.suffix)
            subprocess.run(['ffmpeg','-v','error','-y','-i',str(source),*options,str(part)],check=True)
            part.replace(path)
    return movie, poster


def uri(path):
    mime = 'video/mp4' if path.suffix == '.mp4' else 'image/jpeg'
    return 'data:'+mime+';base64,'+base64.b64encode(path.read_bytes()).decode('ascii')


if __name__=='__main__':
    for name in MEDIA:
        print(name, *(f'{p.stat().st_size/1e6:.2f} MB' for p in prepare(name)), flush=True)
