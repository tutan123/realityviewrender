"""CPU regression checks for training, compressed inference and calibrated mini input."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rvr.core.fixed_condition import FixedCross,PromptCheck
from rvr.training.fit_endpoint import pack_output
from rvr.data.nuscenes_mini import TRAIN,VALID,pose,chase,sync,depth_map,history_ground
from rvr.experiments.probe_layers import choose
from rvr.core.student import config,install,metadata,write_adapter
from rvr.training.train_student import unpatchify


class MiniTests(unittest.TestCase):
    def test_axes(self):
        rec={'translation':[3.,1.,2.],'rotation':[1.,0.,0.,0.]}
        p=pose(rec)
        np.testing.assert_array_equal(p[:3,:3],np.eye(3))
        c=chase()
        self.assertAlmostEqual(np.linalg.det(c[:3,:3]),1.)
        self.assertLess(c[0,3],0)
        self.assertLess(c[2,2],0)
        np.testing.assert_allclose(c[:3,0],[0,-1,0])
        self.assertTrue(set(TRAIN).isdisjoint(VALID))

    def test_alignment(self):
        def seq(times):return [{'timestamp':v} for v in times]
        streams=[seq([0,10,20,30]),seq([1,19,31,41])]
        pairs=sync(streams,3,max_skew=3)
        self.assertEqual([[r['timestamp'] for r in group] for group in pairs],[[0,1],[20,19],[30,31]])
        with self.assertRaises(ValueError):sync(streams,4,max_skew=3)
        with self.assertRaises(ValueError):sync([seq([0,1,1])],2)

    def test_nearest_and_blind(self):
        points=np.array([[i*2,6,2] for i in range(11)]+[[0,30,10]],'f')
        z=depth_map(points,np.eye(4),np.eye(3),100,50)
        self.assertEqual(z[3,0],2.)
        self.assertEqual(z[-1,-1],0.)

    def test_only_recent_direct_static_road_is_reused(self):
        K=np.array([[20,0,16],[0,20,10],[0,0,1]],float)
        rig=chase()
        depth=np.full((3,20,32),1e6)
        # Same road row, with an eligible pixel, a moving car, and a wrong depth.
        z=-rig[2,3]/(rig[2,1]*(15-10)/20+rig[2,2])
        depth[0,15,15:18]=[z,z,1.]
        valid=depth<1e6
        motion=np.zeros_like(valid)
        motion[0,15,16]=True
        image=np.zeros((*valid.shape,3),np.uint8)
        image[0,15,15:18]=172
        history_ground(image,valid,motion,depth,np.stack([rig]*3),K,[0,1800000,2600000])
        self.assertEqual(valid[1].sum(),1)
        self.assertEqual(image[1,15,15,0],172)
        self.assertFalse(valid[2].any())


class StudentTests(unittest.TestCase):
    def test_layout_inverse(self):
        z=torch.randn(1,16,5,6,8)
        torch.testing.assert_close(unpatchify(pack_output(z),z),z)

    def test_fold_is_full_attention_on_repeated_tokens(self):
        torch.manual_seed(12)
        dim=24
        a=nn.Module()
        a.q,a.k,a.v,a.o=(nn.Linear(dim,dim) for _ in range(4))
        a.norm_q=nn.RMSNorm(dim,eps=1e-6)
        a.norm_k=nn.RMSNorm(dim,eps=1e-6)
        x=torch.randn(1,7,dim)
        text=torch.randn(1,2,dim)
        t=torch.cat((text[:,:1],text[:,1:].expand(-1,511,-1)),dim=1)
        fold=FixedCross(a,t,heads=3)
        def split(z):return z.view(1,-1,3,8).transpose(1,2)
        out=F.scaled_dot_product_attention(split(a.norm_q(a.q(x))),split(a.norm_k(a.k(t))),split(a.v(t)))
        reference=a.o(out.transpose(1,2).flatten(2))
        torch.testing.assert_close(fold(x,None),reference,rtol=2e-5,atol=2e-6)

    def test_fixed_prompt(self):
        t=torch.zeros(1,512,10)
        t[0,0]=1
        check=PromptCheck(t)
        self.assertIsNone(check(t))
        t[0,1]=2
        with self.assertRaises(ValueError):check(t)
        with self.assertRaises(ValueError):PromptCheck(t)

    def test_layer_choice(self):
        idx=choose(list(range(30)),5)
        self.assertTrue(all(j-i>1 for i,j in zip(idx,idx[1:])))
        self.assertEqual(len(idx),5)
        self.assertEqual(config('v10')['drop'],[])
        with self.assertRaises(ValueError):config('v10',idx)

    def test_merge_and_reload(self):
        net=nn.Module()
        net.blocks=nn.ModuleList(nn.Module() for _ in range(30))
        fc=nn.Linear(9,4)
        net.blocks[-1].ffn=nn.Sequential(nn.Identity(),nn.Identity(),fc)
        net.head=nn.Module()
        net.head.head=nn.Linear(4,2)
        data=dict(a=torch.randn(2,9),b=torch.randn(4,2),weight=torch.randn(2,4),bias=torch.randn(2))
        x=torch.randn(3,9)
        expected=fc(x)+F.linear(F.linear(x,data['a']),data['b'])
        with TemporaryDirectory() as tmp:
            file=Path(tmp)/'v9.safetensors'
            write_adapter(file,config('v9'),data)
            self.assertEqual(metadata(file),config('v9'))
            install(net,file)
            torch.testing.assert_close(expected,fc(x))
            torch.testing.assert_close(data['weight'],net.head.head.weight)
            with self.assertRaises(ValueError):install(net,file)
            with self.assertRaises(FileExistsError):write_adapter(file,config('v9'),data)
