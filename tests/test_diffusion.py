import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from rvr.experiments.bench_diffusion import compare
from rvr.core.geometry import intrinsics, window_rays
from rvr.core.model import context_indices
from rvr.core.stream_render import resize_scene, windows
from rvr.training.teacher_pairs import TeacherPairs, load_pair
from rvr.core.tiny_wan import TinyVideo, load_tiny


class FastPathTests(unittest.TestCase):
    def test_short_windows(self):
        from rvr.core.geometry import pack_masks
        valid=np.random.default_rng(2).integers(2,size=(57,32,48),dtype=np.uint8)
        for length in (1,3,5):
            chunks=[]
            read=[]
            for j,start,end in windows(57,length):
                read.extend(range(start,end))
                frames=valid[max(0,start-1):end]
                chunks.append(pack_masks(frames,frames)[:,:,-length:])
                self.assertEqual(end-1,4*(j+length-1))
            self.assertEqual(read,list(range(57)))
            np.testing.assert_array_equal(np.concatenate(chunks,axis=2),pack_masks(valid,valid))
        with self.assertRaises(ValueError):
            list(windows(17,3))

    def test_camera_and_masks(self):
        valid=np.ones((17,32,64),'uint8')
        valid[:,:,0]=0
        valid[:,:2,2:4]=0
        warp=valid[...,None]*np.array([82,200,13],dtype='uint8')
        poses=np.tile(np.eye(4,dtype='f'),(17,1,1))
        K=np.array([[50,0,32],[0,55,16],[0,0,1]],dtype='f')
        d=dict(warp=warp,rgb=warp,valid=valid,motion=valid,K=K,target_K=intrinsics(K,17),
               c2w=poses,target_c2w=poses)
        self.assertIs(resize_scene(d,(64,32)),d)
        shrunk=resize_scene(d,(32,16))
        self.assertEqual(shrunk['valid'].shape,(17,16,32))
        np.testing.assert_array_equal(shrunk['valid'],shrunk['motion'])
        np.testing.assert_array_equal(shrunk['warp'][0,0,:2],[[82,200,13],[0,0,0]])
        np.testing.assert_allclose(shrunk['K'],np.diag([.5,.5,1])@K)
        np.testing.assert_allclose(shrunk['target_K'][3],shrunk['K'])
        self.assertEqual(window_rays(shrunk,0,[0,16],False).shape,(1,30,6))
        self.assertEqual(K[0,0],50)
        with self.assertRaises(ValueError):
            resize_scene(d,(15,16))

    def test_condition_subset(self):
        for h,w in ((23,40),(3,5)):
            n=h*w
            for thin_geo in (True,False):
                keep,sl=context_indices(3,5,2,h,w,'cpu',thin_geo)
                self.assertTrue(torch.all(keep[1:]>keep[:-1]))
                torch.testing.assert_close(keep[sl],torch.arange(3*n,8*n))
                if not thin_geo:
                    torch.testing.assert_close(keep[sl.stop:sl.stop+5*n],torch.arange(8*n,13*n))
                if n%2==0:
                    self.assertEqual(len(keep),n*10 if thin_geo else n*25//2)

    def test_export(self):
        with tempfile.TemporaryDirectory() as root:
            out=Path(root)/'pairs'
            pairs=TeacherPairs(out,2,42,[1,.75,0],'post')
            z=torch.randn(6).bfloat16()
            a,b=torch.randn(2,6)
            terminal=z.float()-.25*a-.75*b
            mask=(z>0).bfloat16()
            pairs.write(0,z,z,z,mask,z,z,z,terminal)
            data=load_pair(out,0)
            torch.testing.assert_close(data['velocity'],.25*a+.75*b)
            torch.testing.assert_close(data['mask'],mask)
            torch.testing.assert_close(data['text'],z)
            with self.assertRaises(FileExistsError):
                TeacherPairs(out,2,42,[1,.75,0],'post')

    def test_pixel_comparison(self):
        black=np.zeros((2,32,32,3),'uint8')
        self.assertTrue(compare(black,black)['exact'])
        self.assertEqual(compare(black,255-black)['psnr_db'],0.)

    @unittest.skipUnless(os.environ.get('TAEW_ROOT'),'set TAEW_ROOT to the pinned checkout')
    @torch.inference_mode()
    def test_tiny_cache(self):
        net=load_tiny(os.environ['TAEW_ROOT'],'cpu',torch.float32)
        c=TinyVideo(net)
        data=np.random.default_rng(4).integers(0,256,(9,48,64,3),dtype=np.uint8)
        x=c.pixels(data)
        # Each emitted group must agree with an offline encode of the prefix
        # available when it was delivered, even at a partial group boundary.
        prefix=net.encode_video(x[None,:5],show_progress_bar=False)
        full=net.encode_video(x[None],show_progress_bar=False)
        full=torch.cat((prefix,full[:,2:]),1)
        video=net.decode_video(full,show_progress_bar=False)
        a=c.push(data[:5])
        first=c.pull(a)
        refs=c.reference(data[[0,8]])
        self.assertEqual(refs.shape,(1,16,2,6,8))
        b=c.push(data[5:])
        last=c.pull(b)
        self.assertEqual((len(first),len(last)),(5,4))
        torch.testing.assert_close(torch.cat([a,b],2).transpose(1,2),full,rtol=2e-5,atol=2e-5)
        expected=(video[0].permute(0,2,3,1).numpy()*255).round()
        np.testing.assert_allclose(np.concatenate([first,last]),expected,atol=1)


if __name__=='__main__':
    unittest.main()
