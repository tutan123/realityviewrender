"""V15 offline regression tests. Set DR_OFFICIAL for source-level contract checks."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.torch import save_file
import torch

from rvr.data.japan_geometry_v15 import tracked_mask
from rvr.official.japan_steps import SplitStep
from rvr.official.official_v12 import upstream,window
from tests.test_versions import scene
from rvr.official.v15 import compare,export_case,prepared,scene_data
from rvr.official.v15_prompt import cached_context


class AlignmentTests(unittest.TestCase):
    def test_masked_downscale_does_not_dark_or_grow_motion(self):
        from rvr.official.v15 import compact
        from rvr.official.official_v12 import from_scene
        d=from_scene(scene(1))
        d['valid'][:]=False
        d['motion'][:]=True
        d['warp'][:]=0
        d['valid'][0,0,0]=True
        d['warp'][0,0,0]=[55,150,240]
        s=compact(d,(32,16))
        self.assertEqual(s['valid'].sum(),1)
        self.assertEqual(s['motion'].sum(),1)
        np.testing.assert_equal(s['warp'][0,0,0],[55,150,240])

    def test_scene_uses_fixed_anchor_and_no_implicit_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'scene.npz'
            d=scene(18)
            np.savez(path,**d)
            p=scene_data(path)[0]
            x=prepared(p)
            self.assertIsNone(x['history_video'])
            self.assertEqual(x['target_cam_c2w'][17,0,3],17)
            np.testing.assert_equal(window(p,17,37)[4][:,0,3],np.full(5,17))
            d['target_c2w'][1,3,0]=1
            np.savez(path,**d)
            with self.assertRaises(ValueError):scene_data(path)

    def test_different_values_not_uint8_wrap(self):
        a=np.array([255,0],np.uint8)
        self.assertEqual(compare(a,a[::-1]),dict(oracle_mae=255,max_error=255,different_values=2))
        with self.assertRaises(ValueError):compare(a,a[:1])

    def test_fixed_prompt_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache=Path(tmp)/'cache.safetensors'
            x=torch.zeros(1,512,4096,dtype=torch.bfloat16)
            x[:,0]=1
            save_file({'context':x},str(cache),metadata={'prompt':'car'})
            with self.assertRaises(ValueError):cached_context(cache,'car')
            x[:,1]=1
            save_file({'context':x},str(cache),metadata={'prompt':'car'})
            with self.assertRaises(ValueError):cached_context(cache,'other')
            self.assertTrue(torch.equal(x,cached_context(cache,'car')))

    def test_points_behind_vehicle_keep_static_identity(self):
        points=np.array([[[[0.,0.,4.],[0.,0.,12.],[0.,0.,4.],[1.9,0.,4.]]]])
        valid=np.array([[[True,True,False,True]]])
        box=dict(rotation=[1,0,0,0],size=[2,4,2],translation=[0,0,4])
        mask=tracked_mask(points,valid,[box],np.eye(4))
        np.testing.assert_equal(mask,[[[True,False,False,True]]])

    def test_split_step_keeps_history_and_switches_time(self):
        calls=[]
        class Model:
            def sample(self,hist,x,*args):
                calls.append((hist,x,args[5]))
                return x+1
        out=SplitStep(Model(),Model()).sample(42,0,*range(5),[1.,5/6,0.])
        self.assertEqual(calls,[(42,0,[1.,5/6]),(42,1,[5/6,0.])])
        self.assertEqual(out,2)


@unittest.skipUnless(os.environ.get('DR_OFFICIAL'),'optional author checkout')
class UpstreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        upstream(Path(os.environ['DR_OFFICIAL']))

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    @torch.inference_mode()
    def test_paged_text_matches_direct_text(self):
        from driverender.models.wan_video_text_encoder import WanTextEncoder
        from rvr.official.v15_prompt import paged_context
        cfg=dict(vocab=64,dim=32,dim_attn=32,dim_ffn=64,num_heads=4,num_layers=2)
        model=WanTextEncoder(**cfg).bfloat16().eval()
        ids=torch.tensor([[10,4,10,1,0,0]])
        mask=(ids!=0).long().cuda()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'test.pth'
            torch.save(model.state_dict(),path)
            expected=model.cuda()(ids.cuda(),mask)
            with torch.device('meta'):empty=WanTextEncoder(**cfg)
            actual=paged_context(empty.eval(),path,ids,mask)
            self.assertTrue(torch.equal(actual,expected))

    def test_history_only_fills_static_holes_and_protects_current_pixels(self):
        from realityview.render import project
        k=np.array([[10.,0,100],[0,10.,100],[0,0,1.]])
        def cloud(pts,values,moving):
            colors=np.repeat(np.array(values,np.uint8)[:,None],3,axis=1)
            return np.array(pts,'f'),colors,np.array(moving,bool)
        old=cloud([[0,0,10],[2,0,10],[4,0,10]],[40,80,120],[0,1,0])
        new=cloud([[0,0,20],[0,0,10]],[20,240],[0,1])
        (rgb,z,valid,dynamic),_=project([old,new],1,np.eye(4),k,history_frames=1)
        self.assertEqual(rgb[100,100,0],240)
        self.assertTrue(dynamic[100,100])
        self.assertFalse(valid[100,102])
        self.assertEqual(rgb[100,104,0],120)
        self.assertFalse(dynamic[100,104])
        (_,_,current,_),_=project([old,new],1,np.eye(4),k,history_frames=0)
        self.assertFalse(current[100,104])

    def test_native_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            d=scene(17)
            d['warp']=np.zeros((17,480,832,3),np.uint8)
            d['warp'][:,1,2,0]=237
            d['valid']=d['warp'][...,0]>0
            d['motion']=d['valid'].copy()
            np.savez(folder/'s.npz',**d)
            y=export_case(folder/'s.npz',folder/'prepared')
            self.assertTrue(np.array_equal(y['warp'],d['warp']))
            self.assertEqual(y['pose'][-1,0,3],16)
            with self.assertRaises(FileExistsError):export_case(folder/'s.npz',folder/'prepared')

    def test_seed_masks_history_schedule(self):
        from types import SimpleNamespace as NS
        from driverender.pipelines.wan_video_driverender import DriveRenderPipeline
        from driverender.rollout import window_plan
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.latent_encoder=NS(point_cloud_patch_embedding=NS(mask_patchify=True),
                                       source_patch_embedding=NS(mask_patchify=None),use_motion_mask=True)
                self.use_history_stream=True
                self.history_cross_attn=False
                self.calls=[]
            def prepare_window(self,x,h,hm,points,mask,*rest):
                self.calls.append((x,h,hm,mask))
                return ()
            def denoise(self,x,t,text,cache):return torch.zeros_like(x)
        dit=Toy()
        pipe=DriveRenderPipeline(dit,None,None,None)
        points=torch.zeros((1,16,5,4,4),dtype=torch.bfloat16)
        history=None
        self.assertEqual(window_plan(18,pad_last_window=True),[(0,5,0,17),(5,10,17,37)])
        for n in (17,20):
            mask=np.ones((n,32,32),bool)
            z=pipe(points=points,alpha=mask,motion=~mask,history=history,camera=None,
                   references=None,reference_camera=None,seed=7,steps=2,sampler='euler')
            history=z[:,:,-3:]
        noise=torch.randn((2,*points.shape[1:]),generator=torch.Generator().manual_seed(7)).to(points)
        self.assertTrue(torch.equal(dit.calls[0][1],noise[1:2,:,:3]))
        self.assertTrue(torch.equal(dit.calls[1][1],noise[:1,:,-3:]))
        for x,h,hm,mask in dit.calls:
            self.assertTrue(torch.equal(x,noise[:1]))
            self.assertIsNone(hm)
            self.assertTrue(mask[:,:256].all())
            self.assertFalse(mask[:,256:].any())
        torch.testing.assert_close(pipe.scheduler.sigmas,torch.tensor([1.,5/6,0.]))
