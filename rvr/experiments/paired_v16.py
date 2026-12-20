"""A paired audit of deployed V16 predictions. Public output has scores, never pixels."""
from pathlib import Path
import json
import numpy as np

ROOT=Path('output/v16/eval')


def load(label):
    if label.startswith('jp'):
        ref=Path('tmp/cross/scenes')/label/'reference.npy'
    else:
        ref=Path('tmp/v16/pairs/valid')/label/'rgb.npy'
    return [np.load(ref)[::4]]+[np.load(ROOT/label/(name+'.npy')) for name in ('v14','endpoint','dmd')]


def audit():
    from rvr.evaluation.eval_drive import Scorers
    import torch
    lp=Scorers(None,True).lp
    result={}
    scores=json.loads((ROOT/'scores.json').read_text())
    def tensor(x):
        return torch.from_numpy(np.ascontiguousarray(x)).cuda().permute(0,3,1,2).float()/127.5-1
    for label,scene in scores['scenes'].items():
        y,old,a,b=load(label)
        truth='vs_truth' if label.startswith('jp') else 'vs_teacher'
        rows={}
        for key,x in zip(('v14','endpoint','dmd'),(old,a,b)):
            assert x.shape==y.shape and len(x)==scene['count']
            err=x.astype('f')-y
            with torch.no_grad():
                v=torch.cat([lp(tensor(x[i:i+6]),tensor(y[i:i+6])).flatten() for i in range(0,len(y),6)]).cpu().numpy()
            assert abs(v.mean()-scene['arms'][key][truth]['lpips'])<.0001
            rows[key]=dict(lp=v.tolist(),mae=abs(err).mean((1,2,3)).tolist(),
                           temporal=abs(np.diff(err,axis=0)).mean((1,2,3)).tolist())
        result[label]=rows
        for k in rows['dmd']:
            d=np.array(rows['dmd'][k])-rows['endpoint'][k]
            print(label,k,len(d),int(sum(d<0)),round(d.mean(),5),int(d.argmin()*4+1),int(d.argmax()*4+1))
    Path('benchmarks/v16-pairs.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    audit()
