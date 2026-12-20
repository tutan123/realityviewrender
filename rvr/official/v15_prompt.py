"""Cache the exact upstream RealityView prompt once, without keeping T5 in VRAM."""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from rvr.official.official_checkout import upstream

CACHE=Path('tmp/wan15/realityview.safetensors')


def cached_context(path,prompt):
    with safe_open(str(path),framework='pt') as file:
        if (file.metadata() or {}).get('prompt')!=prompt:
            raise ValueError('Prompt changed. Rebuild the V15 context with v15_prompt.py')
        x=file.get_tensor('context')
    if (x.shape!=(1,512,4096) or x.dtype!=torch.bfloat16
            or not torch.isfinite(x).all() or not x[:,1:].count_nonzero()):
        raise ValueError('Expected non-empty BF16 Wan UMT5 features')
    return x


def paged_context(net,path,ids,mask):
    """Read just the required embedding rows and one uncompressed Wan block at a time.

    A private, file-wide mapping can consume the Windows commit budget even
    if GPU memory is ample. FakeTensorMode gives offsets without such a map.
    """
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():
        layout=torch.load(path,map_location='cpu',weights_only=True)
    expected=net.state_dict()
    if set(layout)!=set(expected):raise ValueError('Unexpected Wan text checkpoint keys')
    for name,t in layout.items():
        if (t.dtype!=torch.bfloat16 or not t.is_contiguous() or t.storage_offset()
                or t.shape!=expected[name].shape
                or getattr(t.untyped_storage(),'_checkpoint_offset',None) is None):
            raise ValueError(f'Expected an uncompressed BF16 Wan tensor with offset: {name}')
    with path.open('rb') as f:
        def read(name,idx=None):
            t=layout[name]
            shape=t.shape if idx is None else t.shape[1:]
            size=t.numel()*t.element_size() if idx is None else t.stride(0)*t.element_size()
            f.seek(t.untyped_storage()._checkpoint_offset+(0 if idx is None else idx*size))
            buf=bytearray(size)
            if f.readinto(buf)!=size:raise IOError(f'Truncated Wan checkpoint: {name}')
            return torch.frombuffer(buf,dtype=t.dtype).view(*shape)

        def evaluate(module,prefix,*args):
            tensors={k:read(prefix+k) for k in module.state_dict()}
            module.load_state_dict(tensors,strict=True,assign=True)
            out=module.cuda()(*args)
            module.to_empty(device='meta')
            return out

        unique,indices=ids.cpu().unique(return_inverse=True)
        if unique.min()<0 or unique.max()>=net.token_embedding.num_embeddings:
            raise ValueError('Unexpected token id')
        table=torch.stack([read('token_embedding.weight',i) for i in unique.tolist()])
        x=table[indices].cuda()
        for i,layer in enumerate(net.blocks):
            x=evaluate(layer,f'blocks.{i}.',x,mask)
        return evaluate(net.norm,'norm.',x)


@torch.inference_mode()
def encode(root,wan_dir,path,paged=False):
    upstream(root)
    from realityview import PROMPT
    from driverender.assets import TEXT_ENCODER,TOKENIZER
    from driverender.models.wan_video_text_encoder import WanTextEncoder,HuggingfaceTokenizer
    tokenizer=HuggingfaceTokenizer(wan_dir/TOKENIZER)
    ids,mask=tokenizer(PROMPT)
    with torch.device('meta'):
        net=WanTextEncoder()
    net.eval().requires_grad_(False)
    mask=mask.cuda()
    if paged:
        x=paged_context(net,wan_dir/TEXT_ENCODER,ids,mask)
    else:
        state=torch.load(wan_dir/TEXT_ENCODER,map_location='cpu',weights_only=True,mmap=True)
        net.load_state_dict(state,strict=True,assign=True)
        device=dict(device='cuda',dtype=torch.bfloat16)
        x=net.token_embedding.to(**device)(ids.cuda())
        del net.token_embedding
        for layer in net.blocks:
            x=layer.to(**device)(x,mask)
            layer.to_empty(device='meta')
        x=net.norm.to(**device)(x)
    x.masked_fill_(mask[:,:,None]==0,0)
    path.parent.mkdir(parents=True,exist_ok=True)
    save_file({'context':x.cpu().contiguous()},str(path),metadata={'prompt':PROMPT})
    cached_context(path,PROMPT)
    print('Saved',path,'tokens',mask.sum().item(),'peak MiB',torch.cuda.max_memory_allocated()/2**20)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',type=Path,required=True)
    p.add_argument('--wan-dir',type=Path,default=CACHE.parent)
    p.add_argument('--out',type=Path,default=CACHE)
    p.add_argument('--paged',action='store_true',help='Bound host commit usage on Windows, PyTorch 2.8+')
    a=p.parse_args()
    torch.set_num_threads(3)
    encode(a.official,a.wan_dir,a.out,a.paged)
