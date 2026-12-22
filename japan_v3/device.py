"""Windows SDPA compatibility for the isolated Pi3X and GMOS-S workers."""


def configure():
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend as S

    torch.set_num_threads(4)
    torch.manual_seed(0)
    if torch.backends.cuda.is_flash_attention_available():
        return
    sdpa = torch.nn.attention.sdpa_kernel
    original = F.scaled_dot_product_attention

    def kernel(backends, *a, **kw):
        if backends == S.FLASH_ATTENTION:
            backends = [S.EFFICIENT_ATTENTION, S.MATH]
        return sdpa(backends, *a, **kw)

    def limited(q, k, v, *a, **kw):
        # Only split queries for unmasked, noncausal attention. Never split K/V.
        if (
            q.ndim != 4
            or q.shape[-2] < 512
            or a
            or kw.get("is_causal")
            or kw.get("attn_mask") is not None
            or kw.get("dropout_p")
            or not q.is_cuda
        ):
            return original(q, k, v, *a, **kw)
        params = torch.backends.cuda.SDPAParams(q, k, v, None, 0.0, False, False)
        # Local Pi3X builds can enter a math-only context. Probe capability
        # inside the candidate backend, otherwise it always reports False.
        with sdpa(S.EFFICIENT_ATTENTION):
            if torch.backends.cuda.can_use_efficient_attention(params):
                return original(q, k, v, *a, **kw)
        n = max(1, min(512, 32_000_000 // (q.shape[0] * q.shape[1] * k.shape[-2])))
        with sdpa(S.MATH):
            return torch.cat(
                [original(part, k, v, *a, **kw) for part in q.split(n, dim=-2)], dim=-2
            )

    # These libraries import SDPA by name. Install before importing them, in this worker only.
    torch.nn.attention.sdpa_kernel = kernel
    F.scaled_dot_product_attention = limited
