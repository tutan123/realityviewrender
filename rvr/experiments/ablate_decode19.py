"""Isolate the second tiny decode by alternating its use on the very same latents."""
import json
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import torch
from rvr.experiments.compare_official18 import ROOT,CASES,case,conditions,TINY,RUN,Session,Predictor,attach,prefix
from rvr.live.v18_detail import fuse_current,hybrid
from rvr.core.tiny_wan import TinyVideo


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    session=Session(2,TINY,True)
    attach(session,RUN/'endpoint.safetensors')
    for name in CASES:
        path,seed=case(name)
        _,data=conditions(path)
        dest=ROOT/name
        y=np.load(dest/'hybrid.npy')
        model=Predictor(session,seed)
        frames=[]
        times=[]
        for i in range(len(y)):
            x=prefix(data,i)
            obs=[x[k][-1] for k in ('warp','valid','motion')]
            start=perf_counter()
            z,video=model.push(x,i)
            torch.cuda.synchronize()
            t={'core':perf_counter()-start}
            for dual in ((True,False) if i%2 else (False,True)):
                start=perf_counter()
                if dual:
                    fresh=TinyVideo(session.tiny).pull(z)[-1]
                    dual_rgb=hybrid(video[-1],fresh,*obs)
                else:
                    rgb=fuse_current(video[-1],*obs)
                torch.cuda.synchronize()
                t['dual' if dual else 'single']=perf_counter()-start
            if not np.array_equal(y[i],dual_rgb):raise ValueError('Cannot reproduce the V18 control')
            frames.append(rgb)
            times.append(t)
        np.save(dest/'single.npy',frames)
        (dest/'decode.json').write_text(json.dumps(times,allow_nan=False))
        print(name,len(frames),flush=True)


if __name__=='__main__':
    run()
