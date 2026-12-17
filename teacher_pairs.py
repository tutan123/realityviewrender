"""Small, local-only export of conditional regression targets, not a training loop."""
from pathlib import Path
import torch
from safetensors.torch import save_file, load_file


class TeacherPairs:
    """Save the exact noise, history, conditions and frozen terminal latent per window."""
    def __init__(self,root,steps,seed,sigmas,camera):
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=False)
        self.info=dict(schema='dr-endpoint-v1',teacher=f'1.3b_{steps}step',
                       seed=str(seed),sigmas=','.join(map(str,sigmas)),camera=camera,
                       history='noise_then_teacher',codec='wan',clean='false')

    def write(self,index,history,noise,geometry,mask,refs,text,rays,terminal):
        # Binary masks are large. Store losslessly as bytes. The same prompt
        # embedding is shared by all windows from this render.
        if index==0:
            save_file({'text':text.detach().cpu().contiguous()},self.root/'text.safetensors')
        fields=dict(history=history,noise=noise,geometry=geometry,mask=mask.byte(),
                    refs=refs,rays=rays,terminal=terminal)
        save_file({k:t.detach().to(device='cpu',copy=True).contiguous() for k,t in fields.items()},
                  self.root/f'window_{index:05d}.safetensors',
                  metadata=dict(self.info,window=str(index)))


def load_pair(folder,index,device='cpu'):
    root=Path(folder)
    pair=load_file(root/f'window_{index:05d}.safetensors',device=device)
    pair.update(load_file(root/'text.safetensors',device=device))
    pair['mask']=pair['mask'].to(pair['noise'].dtype)
    # For sigma 1 -> 0, z_final = noise - predicted_velocity.
    pair['velocity']=pair['noise'].float()-pair['terminal'].float()
    return pair
