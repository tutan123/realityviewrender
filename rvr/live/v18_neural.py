"""Ablate the history camera and stateful decoding without changing V16 weights."""
from pathlib import Path

import cv2
import numpy as np
import torch
from rvr.core.short_window import Predictor
from rvr.core.stream_render import Session
from rvr.core.student import attach
from rvr.core.tiny_wan import TinyVideo
from rvr.training.v16_pairs import CACHE,TINY,clips
from rvr.training.v16_train import RUN
from rvr.evaluation.v16_eval import prefix,OUT

ROOT=Path('output/v18')


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    session=Session(2,TINY,True)
    attach(session,RUN/'endpoint.safetensors')
    for label,_,seed,n in clips('valid'):
        dest=ROOT/label
        dest.mkdir(parents=True,exist_ok=True)
        with np.load(CACHE/'valid'/label/'inputs.npz') as raw:data=dict(raw)
        for zero,key in [(False,'same'),(True,'zero')]:
            model=Predictor(session,seed)
            seq=[]
            independent=[]
            for i in range(5*n):
                z,frames=model.push(prefix(data,i),i,zero_history_rays=zero)
                seq.append(frames[-1])
                independent.append(TinyVideo(session.tiny).pull(z)[-1])
            if not zero:
                if not np.array_equal(seq,np.load(OUT/label/'endpoint.npy')):
                    raise ValueError('Endpoint control could not be repeated')
            else:np.save(dest/'zero.npy',seq)
            np.save(dest/(key+'_fresh.npy'),independent)
            print('done',label,key,flush=True)


if __name__=='__main__':
    run()
