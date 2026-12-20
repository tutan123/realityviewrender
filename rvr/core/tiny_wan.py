"""Optional, pinned TAEW2.1 adapter for Wan-normalized video latents.

See one_step.md for the upstream implementation and weights. Nothing is
downloaded on import. The only extra model format accepted is safetensors.
"""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import torch


def load_tiny(root, device='cuda', dtype=torch.float16):
    path=Path(root)/'taehv.py'
    weights=Path(root)/'safetensors/taew2_1.safetensors'
    for file,expected in (
        (path,'99545f093b36c16297ad182ce18a5dce2ebc98bb611f5e8dfa2dce431ba39ce2'),
        (weights,'04766eac0221b5390b985ae3fdcca652cbb4b1e8b82b28ea7ff89dfad1b1a93f'),
    ):
        data=file.read_bytes()
        if file==path:
            data=data.replace(b'\r\n',b'\n')
        if hashlib.sha256(data).hexdigest()!=expected:
            raise ValueError(f'Unexpected TAEW2.1 file {file}. Check the pinned version in docs/one_step.md')
    spec=importlib.util.spec_from_file_location('taehv_pinned',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TAEHV(str(weights),arch_name='taew2_1').eval().to(device=device,dtype=dtype)


class TinyVideo:
    """Batch one. Keep just the previous input to each temporal residual block."""
    def __init__(self,net):
        self.net=net
        self.like=next(net.parameters())
        self.enc={}
        self.dec={}
        self.tail=None
        self.first_dec=True

    @staticmethod
    def run(layers,x,state):
        # Rows are consecutive frames, never different batch items.
        for i,layer in enumerate(layers):
            if type(layer).__name__=='MemBlock':
                prev=state.get(i)
                if prev is None:
                    prev=torch.zeros_like(x[:1])
                past=torch.cat((prev,x[:-1]),0)
                state[i]=x[-1:].clone()
                x=layer(x,past)
            else:
                x=layer(x)
        return x

    def pixels(self,frames):
        return torch.from_numpy(np.ascontiguousarray(frames)).permute(0,3,1,2).to(self.like)/255

    def reference(self,frames):
        # Independent stills. Never change streaming state when encoding references.
        x=self.pixels(frames)[:,None]
        z=self.net.encode_video(x,show_progress_bar=False)
        return z[:,0].transpose(0,1)[None].float()

    def push(self,frames):
        if not len(frames) or len(frames)%4!=int(self.tail is None):
            raise ValueError('Expected 4k+1 frames at startup, then 4k')
        x=self.pixels(frames)
        if self.tail is not None:
            # Finish the preceding group with newly arrived data for the cache
            # only. Its provisional latent has already been displayed.
            self.run(self.net.encoder,torch.cat((self.tail,x[:3])),self.enc)
            x=x[3:]
        self.tail=x[-1:].clone()
        parts=[self.run(self.net.encoder,b,self.enc) for b in x[:-1].split(4) if len(b)]
        # TAEW pads the END of a 4k+1 input. Prefix padding would delay RGB
        # by three frames. Discard provisional state to avoid accumulating it.
        parts.append(self.run(self.net.encoder,self.tail.expand(4,-1,-1,-1),self.enc.copy()))
        z=torch.cat(parts)
        return z.transpose(0,1)[None].float()

    def pull(self,z):
        x=z[0].transpose(0,1).to(self.like)
        frames=torch.cat([self.run(self.net.decoder,b,self.dec) for b in x.split(1)])
        if self.first_dec:
            frames=frames[self.net.frames_to_trim:]
            self.first_dec=False
        if not torch.isfinite(frames).all():
            raise FloatingPointError('Non-finite TAEW output')
        return (frames.float().clamp_(0,1)*255).round().byte().permute(0,2,3,1).cpu().numpy()
