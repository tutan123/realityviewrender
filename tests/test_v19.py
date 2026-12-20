import unittest
import torch
import numpy as np
from rvr.live.v18_detail import hybrid,fuse_current
from rvr.geometry.v18_tracks import Observation
from rvr.geometry.v19_tracks import associate
from rvr.live.v19_detail import gated
from rvr.training.psr19 import velocity,fit
from rvr.experiments.compare_official18 import case
from rvr.media.film_official18 import CUTS
from rvr.evaluation.score_official18 import masked_mae


class V19Tests(unittest.TestCase):
    def test_same_decode_and_holes(self):
        rng=np.random.default_rng(980)
        rgb,fresh,warp=rng.integers(0,256,size=(3,32,48,3),dtype='uint8')
        valid=rng.random((32,48))>.15
        moving=rng.random(valid.shape)>.5
        x=fuse_current(rgb,warp,valid,moving)
        np.testing.assert_array_equal(x,hybrid(rgb,rgb,warp,valid,moving))
        np.testing.assert_array_equal(x[~valid],rgb[~valid])
        alt=warp.copy()
        alt[~valid]=0
        np.testing.assert_array_equal(gated(rgb,fresh,warp,valid,moving),gated(rgb,fresh,alt,valid,moving))
        np.testing.assert_array_equal(gated(rgb,fresh,warp,valid,moving,texture=0)[~valid],rgb[~valid])
        with self.assertRaises(ValueError):gated(rgb,fresh,warp,valid,moving,texture=-1)

    def test_mask_score(self):
        x=np.zeros((3,1,2,3),'uint8')
        y=x.copy()
        y[:,:,:1]=255
        mask=y[...,0]>0
        self.assertEqual(masked_mae(x,y,mask),255.)
        self.assertIsNone(masked_mae(x,y,mask&~mask))
        with self.assertRaises(ValueError):masked_mae(x,y,mask[0])

    def test_seed_and_scene_alignment(self):
        self.assertEqual(len(CUTS),9)
        self.assertEqual(len({case(c[0])[0] for c in CUTS}),7)
        self.assertEqual([c[0] for c in CUTS[:2]],[c[0] for c in CUTS[2:4]])
        self.assertEqual(case('jp15367-history')[1],case('jp15367-stream')[1])
        self.assertEqual(case('mini0103')[1],91103)
        with self.assertRaises(ValueError):case('jp15367-front')

    def test_psr_velocity_sign_and_fit(self):
        a=torch.arange(6).view(3,2).float()
        b=a+1
        z=torch.ones_like(a)
        end=z-a/6-b*5/6
        torch.testing.assert_close(velocity(z,end),a/6+b*5/6)
        torch.testing.assert_close(velocity(z,z-a/6,1,5/6),a)
        with self.assertRaises(ValueError):velocity(z,end,.3,.3)
        torch.testing.assert_close(fit([(torch.eye(3),a)],0),a)

    def test_tracker_respects_competing_neighbors(self):
        def obs(x,c):
            return Observation(np.array([x,0.,1.]),c,np.ones(4),8,color=np.zeros(3))
        a,b=obs(0,0),obs(.1,1)
        previous,n=associate([a,b],[],0)
        self.assertEqual(a.track,b.track)
        x,y=obs(-.1,2),obs(.1,2)
        associate([x,y],previous,n)
        self.assertNotEqual(x.track,y.track)
        self.assertNotIn(a.track,(x.track,y.track))
