"""Build an offline V13 report from exported training and validation results.

The default page contains numeric results only. --private adds local video,
which must stay under the ignored output directory.
"""
import argparse
import json
from pathlib import Path

ARMS = ['v10','endpoint','dmd']


def report(train, metrics):
    rows = train['records']
    if len(rows) != train['generator_steps'] or not rows:
        raise ValueError('Training record count mismatch')
    if any(set(metrics[a]['mini']) != set(metrics['v10']['mini']) or
           set(metrics[a]['tokyo']) != set(metrics['v10']['tokyo']) for a in ARMS):
        raise ValueError('Need the same scenes in all arms')
    if not metrics['v10']['tokyo'] or metrics['v10']['tokyo_mean'].get('lpips') is None:
        raise ValueError('Run the full evaluation with --tokyo --lpips')
    def avg(k):return sum(r[k] for r in rows)/len(rows)
    def means(arm):
        item = metrics[arm]
        # Use only the same Tokyo scenes here.
        timings = [item['timings'][k] for k in item['tokyo']]
        return dict(mini=item['mini_mean'], tokyo=item['tokyo_mean'],
                    fps=sum(r['frames'] for r in timings)/sum(r['seconds'] for r in timings))
    return dict(steps=len(rows), aux=train['auxiliary_steps'], ratio=train['ratio'],
                weight=train['weight'], sigma=train['sigma'], time=train['seconds'],
                allocated=train['peak_allocated_mib'], reserved=train['peak_reserved_mib'],
                before=avg('base_flow'), after=avg('learned_flow'), train=rows,
                cases=sorted(metrics['v10']['tokyo']), means={a:means(a) for a in ARMS},
                tokyo={a:metrics[a]['tokyo'] for a in ARMS})


def media(out, scenes):
    import numpy as np
    from rvr.media.review_v12 import clip
    def view(key):
        return [np.load(out/f'{key}-{k}.npy') for k in ARMS]
    road = [np.concatenate(view(key),axis=2) for key in ['local-full','passing-full']]
    cars = clip(out,'v13-cars',np.concatenate(road),
                '左为 V10，中间仅继续拟合终点，右为加入 DMD。先四路后六路，各 5.7 秒，三列使用相同种子。')
    tokyo = []
    for name in (4651,1987):
        key = f'jp{name}-front'
        ref = np.load(scenes/key/'reference.npy')
        v,c,d = view(f'{key}-{57000+name}')
        tokyo.append(np.concatenate([np.concatenate([ref,v],2),np.concatenate([c,d],2)],1))
    japan = clip(out,'v13-front',np.concatenate(tokyo),
                 '左上为留出实拍，右上为 V10，左下仅继续拟合终点，右下加入 DMD。展示夜间和白天各一个种子。')
    return cars + japan


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,default=Path('output/v13/pilot/train.json'))
    p.add_argument('--eval',type=Path,default=Path('output/v13/heldout'))
    p.add_argument('--scenes',type=Path,default=Path('tmp/v12/scenes'))
    p.add_argument('--private',action='store_true')
    a=p.parse_args()
    if not a.eval.resolve().is_relative_to(Path('output').resolve()):
        p.error('Write reviews to an experiment folder under output/')
    train=json.loads(a.train.read_text())
    metrics=json.loads((a.eval/'metrics.json').read_text())
    summary=report(train, metrics)
    page=(Path(__file__).resolve().parents[2]/'reports/archive/06-dmd.html').read_text('utf8')
    start=page.index('>',page.index('<script id="measurements"'))+1
    end=page.index('</script>',start)
    encoded=json.dumps(summary, allow_nan=False, separators=(',',':')).replace('<',r'\u003c')
    page=page[:start]+encoded+page[end:]
    if a.private:
        page=page.replace('<!--FILM-->',media(a.eval,a.scenes))
        page=page.replace('<!--PRIVATE-->','<p class="warn">本机私有视频，请勿上传。仅用于研究和回放。</p>')
    (a.eval/('review.html' if a.private else 'numbers.html')).write_text(page,encoding='utf8')
