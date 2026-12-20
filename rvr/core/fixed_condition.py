"""Constant-fold a one-step DriveRender model for a one-token, zero-padded prompt.

There are exactly two distinct keys per head. Softmax over the one prompt token
and 511 identical padding tokens reduces to a single logistic probability. The
output projection is affine in the 12 probabilities. Retain query/RMSNorm and
all 30 image blocks. Reassociation changes rounding in BF16.
"""
import math
import torch
import torch.nn.functional as F
from torch import nn


class PromptCheck(nn.Module):
    def __init__(self,text):
        super().__init__()
        if (text.ndim!=3 or text.shape[0]!=1 or text.shape[1]!=512 or
                text[:,1:].count_nonzero().item()!=0):
            raise ValueError('Only one prompt token followed by 511 zero tokens is supported')
        self.register_buffer('first',text[:,:1].bfloat16().clone())

    def forward(self,text):
        if (text.shape!=(1,512,self.first.shape[-1]) or not torch.equal(text[:,:1],self.first)
                or text[:,1:].count_nonzero().item()!=0):
            raise ValueError('Fixed prompt mismatch')
        return None


class FixedCross(nn.Module):
    @torch.no_grad()
    def __init__(self,attn,context,heads=12):
        super().__init__()
        self.q=attn.q
        self.norm_q=attn.norm_q
        self.heads=heads
        dim=self.q.out_features
        k=self.norm(attn.k(context),attn.norm_k)[0,:2].float()
        v=attn.v(context)[0,:2].float()
        w=attn.o.weight.float()
        # The padding value contributes in every head irrespective of query.
        self.register_buffer('base',F.linear(v[1],w,attn.o.bias.float()))
        self.register_buffer('keys',(k[0]-k[1])/math.sqrt(dim//heads))
        delta=(w*(v[0]-v[1])).reshape(dim,heads,-1).sum(-1)
        self.register_buffer('values',delta.contiguous())

    @staticmethod
    def norm(x,layer):
        return F.rms_norm(x.float(),(x.shape[-1],),layer.weight.float(),1e-6).to(x.dtype)

    def forward(self,x,context):
        q=self.norm(self.q(x),self.norm_q)
        logit=(q.float()*self.keys).unflatten(-1,(self.heads,-1)).sum(-1)
        prob=torch.sigmoid(logit-math.log(511.))
        return F.linear(prob,self.values,self.base).to(x.dtype)


@torch.no_grad()
def fold(net,text):
    check=PromptCheck(text)
    context=net.text_embedding(text.bfloat16())
    for block in net.blocks:
        block.cross_attn=FixedCross(block.cross_attn,context)
    net.text_embedding=check
    e,mod=net.time(1.,False)
    net.register_buffer('fixed_e',e)
    net.register_buffer('fixed_mod',mod)
    del net.time_embedding,net.time_projection


def skeleton():
    """Construct only shapes for a packed checkpoint. No full-sized weights are allocated."""
    from rvr.core.model import Renderer,DIM
    with torch.device('meta'):
        net=Renderer()
        for block in net.blocks:
            block.cross_attn=FixedCross(block.cross_attn,torch.empty(1,2,DIM))
        del net.time_embedding,net.time_projection
        net.register_buffer('fixed_e',torch.empty(1,1,DIM))
        net.register_buffer('fixed_mod',torch.empty(1,6,DIM))
    net.text_embedding=PromptCheck(torch.zeros(1,512,4096))
    return net
