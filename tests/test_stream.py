"""Mask boundary checks on CPU and optional real-codec equivalence test on CUDA."""
import unittest
import numpy as np
import torch
from rvr.core.geometry import pack_masks

class StreamTests(unittest.TestCase):
    def test_continuation(self):
        v,m=np.random.default_rng(1).integers(2,size=(2,57,48,64),dtype=np.uint8)
        got=[pack_masks(v[:17],m[:17])]
        for first in (17,37):
            s=slice(first-1,first+20)
            got.append(pack_masks(v[s],m[s])[:,:,-5:])
        np.testing.assert_array_equal(pack_masks(v,m),np.concatenate(got,axis=2))

    @unittest.skipUnless(torch.cuda.is_available(),'requires CUDA and local Wan VAE')
    @torch.inference_mode()
    def test_cache(self):
        from rvr.core.stream_render import CausalVideo
        from infer import encode,decode,load_vae
        vae=load_vae()
        data=np.random.default_rng(34).integers(256,size=(37,96,160,3),dtype=np.uint8)
        full=encode(vae,data)
        reference=decode(vae,full)
        c=CausalVideo(vae)
        a=c.push(data[:17])
        first=c.pull(a)
        encode(vae,data[:1])
        b=c.push(data[17:])
        last=c.pull(b)
        err=(torch.cat([a,b],2)-full).abs().max().item()
        pix=np.abs(np.concatenate([first,last]).astype('f')-reference)
        print('latent max',err,'RGB mean/max',pix.mean(),pix.max())
        self.assertLess(err,.05)
        self.assertLess(pix.mean(),.35)
        self.assertEqual(first.shape[0],17)
        self.assertEqual(last.shape[0],20)
if __name__=='__main__':
    unittest.main()
