import unittest
import numpy as np
import torch

from rvr.live.causal_road import causal_indices, displayed_only, PlanarRig, CAMERAS
from rvr.live.guard_v14 import guard
from rvr.core.short_window import current_inputs, last_three
from rvr.core.student import config


class ShortWindowTests(unittest.TestCase):
    def test_no_future_inputs_and_bounded_clip(self):
        rng=np.random.default_rng(17)
        n=25
        d={k:rng.integers(0,255,(n,32,48,3),dtype=np.uint8) for k in ('rgb','warp')}
        for k in ('valid','motion'):
            d[k]=rng.random((n,32,48))>.5
        for k in ('c2w','target_c2w','K','target_K'):
            d[k]=np.stack([np.eye(4 if 'c2w' in k else 3,dtype='f')]*n)
            d[k][:,0,-1]=np.arange(n)
        bounded={k:v[4:17].copy() for k,v in d.items()}
        corrupted={k:v.copy() for k,v in d.items()}
        for x in corrupted.values():x[17:]=0
        for mode in [True,False]:
            ref=current_inputs(d,4,mode)
            np.testing.assert_array_equal(ref[1],d['rgb'][[12,16]])
            for candidate,i in [(bounded,3),(corrupted,4)]:
                for x,y in zip(ref,current_inputs(candidate,i,mode)):
                    np.testing.assert_array_equal(x,y)
            with self.assertRaises(ValueError):
                current_inputs(bounded,4,mode)

    def test_state_and_schema(self):
        z=torch.ones(1,1,1,2,2,requires_grad=True)
        h=last_three(torch.zeros(1,1,3,2,2),z)
        self.assertFalse(h.requires_grad)
        self.assertEqual(h.shape[2],3)
        self.assertEqual(h.sum(),4)
        self.assertEqual(config('v14-still')['window_latents'],1)
        self.assertEqual(config('v10')['window_latents'],5)

    def test_packet_offsets_and_hidden_tail(self):
        packets=[dict(pts=i,pos=i*100,size=100,flags='D' if i==3 else '')
                 for i in range(4)]
        sei=[(a,101+i,2.) for i,a in enumerate([1,102,154,210,303])]
        self.assertEqual(displayed_only(sei,packets),[(0,101,2.),(2,104,2.)])
        packets[1]['pts']=0
        with self.assertRaises(ValueError):displayed_only(sei,packets)

    def test_common_clock_skips_gaps(self):
        stream=causal_indices(set(range(100))-{7,8,9,10,11,12,13},25)
        self.assertTrue(np.all(np.diff(stream)>0))
        self.assertIn(6,stream)
        self.assertNotIn(7,stream)
        with self.assertRaises(ValueError):causal_indices(range(10),9)

    def test_projection_has_no_future_camera_state(self):
        rig=PlanarRig()
        x={c:np.full((480,640,3),77,np.uint8) for c in CAMERAS}
        r=rig.push(11,10,x)
        self.assertTrue((r['warp'][r['valid']]==77).all())
        rig.push(15,10,x)
        self.assertAlmostEqual(rig.distance,40/36)
        with self.assertRaises(ValueError):rig.push(15,10,x)
        rig.push(35,10,x)
        self.assertEqual(len(rig.past),1)


class GuardTests(unittest.TestCase):
    def test_color_protection(self):
        x=np.full((96,160,3),[36,158,45],np.uint8)
        x[:3]=[255,0,0]
        valid=np.zeros(x.shape[:2],bool)
        valid[10:16,2:7]=True
        moving=np.zeros_like(valid)
        moving[20:23,30:35]=True
        y,_=guard(x,x,valid,moving)
        np.testing.assert_array_equal(x[valid|moving],y[valid|moving])
        np.testing.assert_array_equal(x[:3],y[:3])
        np.testing.assert_array_equal(x[:,75:85],y[:,75:85])
        self.assertTrue(y[28,4,1]<x[28,4,1])

    def test_handoff_support(self):
        x=np.full((96,160,3),60,np.uint8)
        moving=np.zeros(x.shape[:2],bool)
        moving[42:60,25:45]=True
        y,_=guard(x,x+15,moving,moving)
        self.assertTrue(y[50,30,0]>60)
        self.assertTrue((y[42,25]==60).all())
        z,_=guard(x,x+15,~moving,moving)
        self.assertTrue((z[moving]==60).all())
        w,_=guard(x,x+140,moving,moving)
        self.assertTrue((w[moving]==60).all())
