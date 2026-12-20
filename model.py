"""Experimental DriveRender 1.3B forward, based on paper B.1 and Wan2.1.

The upstream 1.3B release confirms post-attention projection and a shared
timestep. Keep the historical CLI options for controlled comparisons.
"""
import time
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

DIM, HEADS, HEAD_DIM = 1536, 12, 128
DTYPE = torch.bfloat16


def grid_rope(t, h, w, device):
    # Paper eqs. 6-8. Spatial order is row, column like Wan.
    axes = torch.meshgrid(torch.as_tensor(t, device=device),
                          torch.arange(h, device=device), torch.arange(w, device=device),
                          indexing='ij')
    phases = []
    for axis, pairs in zip(axes, (22, 21, 21)):
        inv = 10000. ** (-torch.arange(pairs, device=device, dtype=torch.float64)/pairs)
        phases.append(axis.reshape(-1, 1) * inv)
    phase = torch.cat(phases, -1).float()
    return torch.polar(torch.ones_like(phase), phase)[:, None, :]


def rotate(x, phase):
    z = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    return torch.view_as_real(z * phase).flatten(-2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.k, self.v, self.o = (nn.Linear(DIM, DIM) for _ in range(4))
        self.norm_q = nn.RMSNorm(DIM, eps=1e-6)
        self.norm_k = nn.RMSNorm(DIM, eps=1e-6)

    def forward(self, x, context, phase=None, query_slice=None):
        def norm(y, layer):
            return F.rms_norm(y.float(), (DIM,), layer.weight.float(), 1e-6).to(DTYPE)
        query = x if query_slice is None else x[:,query_slice]
        q = norm(self.q(query), self.norm_q).unflatten(-1, (HEADS, HEAD_DIM))
        k = norm(self.k(context), self.norm_k).unflatten(-1, (HEADS, HEAD_DIM))
        v = self.v(context).unflatten(-1, (HEADS, HEAD_DIM))
        if phase is not None:
            q = rotate(q, phase if query_slice is None else phase[query_slice])
            k = rotate(k, phase)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        # Disable quadratic-memory math fallback on CUDA.
        with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.FLASH_ATTENTION,
                                             torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
                                             torch.nn.attention.SDPBackend.CUDNN_ATTENTION]):
            out = F.scaled_dot_product_attention(q, k, v)
        return self.o(out.transpose(1, 2).flatten(2))


def modulate(x, shift, scale):
    return (F.layer_norm(x.float(), (DIM,), eps=1e-6) * (1 + scale) + shift).to(DTYPE)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.modulation = nn.Parameter(torch.empty(1, 6, DIM))
        self.cam_encoder = nn.Linear(6, DIM)
        self.projector = nn.Linear(DIM, DIM)
        self.self_attn = Attention()
        self.cross_attn = Attention()
        self.norm3 = nn.LayerNorm(DIM, eps=1e-6)
        self.ffn = nn.Sequential(nn.Linear(DIM, 8960), nn.GELU(approximate='tanh'),
                                 nn.Linear(8960, DIM))

    def forward(self, x, mod, text, phase, rays, camera, target, last=False):
        coeff = (mod + self.modulation.float()).unbind(1)
        # A second time embedding, if requested, is for clean context.
        def parts(y, only_target=False):
            if only_target or len(mod) == 1:
                yield slice(None), y, [v[:1] for v in coeff]
            else:
                for i, sl in [(1,slice(0,target.start)), (0,target), (1,slice(target.stop,None))]:
                    yield sl, y[:, sl], [v[i:i+1] for v in coeff]

        a = torch.cat([modulate(z, c[0], c[1]) for _,z,c in parts(x)], dim=1)
        if camera != 'off':
            cam = self.cam_encoder(rays)
            if camera == 'pre':
                a = self.projector(a + cam)
            elif camera == 'add':
                a = a + self.projector(cam)
            elif camera == 'post':
                a = a + cam
        # No later layer consumes condition outputs in the final block.
        # All K/V and all camera projections still participate in attention.
        y = self.self_attn(a, a, phase, target if last else None)
        if last:
            x = x[:,target]
        if camera == 'post':
            y = self.projector(y)
        for sl, z, c in parts(y, last):
            x[:,sl].addcmul_(z.float(), c[2])
        del a, y
        x.add_(self.cross_attn(self.norm3(x.to(DTYPE)), text))
        for sl, z, c in parts(x, last):
            for chunk in z.split(2048, dim=1):
                chunk.addcmul_(self.ffn(modulate(chunk,c[3],c[4])).float(), c[5])
        return x


def patches(channels):
    layer = nn.Module()
    layer.patch_embedding = nn.Conv3d(channels, DIM, (1,2,2), stride=(1,2,2))
    return layer


def tokenize(layer, x):
    return layer(x.to(DTYPE)).flatten(2).transpose(1,2)


def context_indices(nh, length, nr, h, w, device, thin_geometry=False):
    """Alternating spatial checkerboard for conditions. Never prune denoising queries."""
    t, y, x = torch.meshgrid(torch.arange(nh+2*length+nr),torch.arange(h),torch.arange(w),
                             indexing='ij')
    stop = nh+length if thin_geometry else nh+2*length
    full = (t>=nh) & (t<stop)
    keep = (full | ((x+y+t)%2==0)).flatten().nonzero().flatten()
    start = int((keep < nh*h*w).sum())
    return keep.to(device), slice(start,start+length*h*w)


class Renderer(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedding = patches(16).patch_embedding
        self.latent_encoder = nn.Module()
        self.latent_encoder.source_patch_embedding = source = nn.Module()
        self.latent_encoder.point_cloud_patch_embedding = geom = nn.Module()
        source.rgb_patchify = patches(16)
        geom.rgb_patchify = patches(16)
        geom.mask_patchify = patches(512)
        self.text_embedding = nn.Sequential(nn.Linear(4096,DIM), nn.GELU(approximate='tanh'),
                                             nn.Linear(DIM,DIM))
        self.time_embedding = nn.Sequential(nn.Linear(256,DIM), nn.SiLU(), nn.Linear(DIM,DIM))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(DIM,6*DIM))
        self.blocks = nn.ModuleList([Block() for _ in range(30)])
        self.head = nn.Module()
        self.head.head = nn.Linear(DIM,64)
        self.head.modulation = nn.Parameter(torch.empty(1,2,DIM))

    @classmethod
    def load(cls, path):
        with torch.device('meta'):
            net = cls()
        state = load_file(str(path), device='cpu')
        net.load_state_dict(state, strict=True, assign=True)
        net.to(device='cuda', dtype=DTYPE)
        net.time_embedding.float()
        net.time_projection.float()
        print(f'Loaded {len(state)} tensors, {sum(p.numel() for p in net.parameters()):,} parameters')
        return net.eval()

    def time(self, sigma, clean):
        if hasattr(self,'fixed_e'):
            if sigma!=1. or clean:raise ValueError('Fixed student only supports sigma=1 without clean context')
            return self.fixed_e,self.fixed_mod
        times = torch.tensor([sigma*1000] + ([0.] if clean else []),
                             device='cuda', dtype=torch.float64)
        phases = times[:,None] * 10000.**(-torch.arange(128,device='cuda',dtype=torch.float64)/128)
        e = self.time_embedding(torch.cat([phases.cos(),phases.sin()],1).float())
        return e[:1, None], self.time_projection(e).reshape(-1,6,DIM)

    def sample(self, hist, z, geom, mask, refs, text, rays, sigmas, camera='post', clean=False,
               variant='baseline'):
        started=time.perf_counter()
        _, _, length, hh, ww = z.shape
        h, w, nh, nr = hh//2, ww//2, hist.shape[2], refs.shape[2]
        target = slice(nh*h*w, (nh+length)*h*w)
        times = list(range(nh)) + list(range(nh,nh+length))*2 + [nh+length+8+4*i for i in range(nr)]
        if variant not in ('baseline','last','thin','thin-all'):
            raise ValueError(f'Unknown variant: {variant}')
        # Only the layout is static. Never reuse rays, latents, masks or camera data.
        key=(nh,length,nr,h,w,z.device,variant)
        saved=getattr(self,'_layout',None) if torch.is_inference_mode_enabled() else None
        if saved is not None and saved[0]==key:
            _,phase,keep,target=saved
        else:
            phase=grid_rope(times,h,w,z.device)
            keep=None
            if variant.startswith('thin'):
                keep,target=context_indices(nh,length,nr,h,w,z.device,variant=='thin-all')
                phase=phase.index_select(0,keep)
            if torch.is_inference_mode_enabled():
                self._layout=(key,phase,keep,target)
        if keep is not None:
            rays=rays.index_select(1,keep)
        src = self.latent_encoder.source_patch_embedding.rgb_patchify.patch_embedding
        cloud = self.latent_encoder.point_cloud_patch_embedding
        history = tokenize(src,hist)
        geometry = (tokenize(cloud.rgb_patchify.patch_embedding, geom)
                    + tokenize(cloud.mask_patchify.patch_embedding, mask))
        reference = tokenize(src, refs) if nr else history[:,:0]
        context = self.text_embedding(text.to(DTYPE))
        for sigma, nxt in zip(sigmas,sigmas[1:]):
            e, mod = self.time(sigma, clean)
            x = torch.cat([history, tokenize(self.patch_embedding,z), geometry, reference],1)
            if keep is not None:
                x = x.index_select(1,keep)
            x = x.float()
            for i,block in enumerate(self.blocks):
                last = variant!='baseline' and i==len(self.blocks)-1
                x = block(x,mod,context,phase,rays,camera,target,last)
            shift, scale = (self.head.modulation.float()+e).chunk(2,dim=1)
            v = self.head.head(modulate(x if last else x[:,target],shift,scale))
            v = v.reshape(1,length,h,w,2,2,16).permute(0,6,1,2,4,3,5).reshape_as(z)
            z = z + (nxt-sigma) * v.float()
            if getattr(self,'debug_latents',False):
                print(f'  sigma {sigma:.4f} -> {nxt:.4f}   latent std {z.std().item():.4f}')
            del x
        submitted=time.perf_counter()
        if not torch.isfinite(z).all():
            raise FloatingPointError('Non-finite prediction')
        self.host_ms=((submitted-started)*1000,(time.perf_counter()-submitted)*1000)
        return z
