"""Small CPU tests for V16 training, causal observation boundaries and paired evaluation."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from rvr.core.short_window import current_inputs
from rvr.core.student import config,metadata,write_adapter
from tests.test_versions import scene
from rvr.training.train_student import unpatchify
from rvr.evaluation.v16_eval import prefix,errors
from rvr.evaluation.v16_objects import matches
from rvr.training.v16_pairs import DIMS,clips,aligned_noise
from rvr.training.v16_train import CachedTail,batches,check_pair,generate


class V16Tests(unittest.TestCase):
    def test_delivery_deadline_keeps_boundaries_and_counts_only_stale_samples(self):
        from rvr.live.replay_causal import skip_update
        self.assertFalse(skip_update(0,17,1.,200))
        self.assertFalse(skip_update(16,17,1.,200))
        self.assertFalse(skip_update(8,17,1.,None))
        self.assertFalse(skip_update(8,17,.2,200))
        self.assertTrue(skip_update(12,17,.201,200))

    def test_detector_matching_counts_each_frame_box_once(self):
        box=[0,0,10,10]
        self.assertEqual(matches([],[])['matched'],0)
        self.assertEqual(matches([box],[])['missing'],1)
        self.assertEqual(matches([],[box])['extra'],1)
        self.assertEqual(matches([box,box],[box])['matched'],1)
        self.assertEqual(matches([box],[[0,0,5,10]])['matched'],1)
        self.assertEqual(matches([box],[[0,0,4,10]])['matched'],0)
        with self.assertRaises(ValueError):matches([box],[[0,0,0,5]])

    def test_matching_prioritizes_cardinality_over_one_perfect_box(self):
        a=[[0,0,10,10],[3,0,13,10]]
        b=[[0,0,10,10],[-3,0,7,10]]
        self.assertEqual(matches(a,b)['matched'],2)

    def test_split_is_per_recording_not_per_camera(self):
        def logs(split):
            return {name.split('-')[0] for name,*_ in clips(split)}
        self.assertFalse(logs('train')&logs('valid'))
        self.assertEqual(len(logs('train')),11)
        self.assertEqual(len(logs('valid')),4)
        self.assertEqual(len(batches()),60)
        self.assertEqual(len(set(batches())),60)
        with self.assertRaises(ValueError):list(clips('all'))

    def test_noise_matches_two_shapes_without_changing_global_generator(self):
        global_state=torch.get_rng_state()
        z,h=aligned_noise(120)
        self.assertTrue(torch.equal(torch.get_rng_state(),global_state))
        expected=torch.randn(DIMS,generator=torch.Generator().manual_seed(120)).bfloat16()
        self.assertTrue(torch.equal(z,expected))
        self.assertEqual(h.shape,(1,16,3,24,40))
        self.assertFalse(torch.equal(z[:,:,:3],h))
        self.assertFalse(torch.equal(z,aligned_noise(121)[0]))
        x=dict(noise=z,h=torch.empty(1200,1),ff=torch.empty(1200,1))
        p=dict(noise=z.clone(),terminal=z)
        check_pair(x,p,120)
        p['noise'][0,0,0,0,0]+=1
        with self.assertRaises(ValueError):check_pair(x,p,120)

    def test_prefix_slices_all_views_and_respects_single_calibration(self):
        d=scene(37)
        d['K']=np.repeat(d['K'][None],37,0)
        d['rgb'][:,0,0,0]=np.arange(37)
        for i in (0,1,4,5,9):
            cut=prefix(d,i)
            self.assertEqual(cut['K'].shape,(4*i+1,3,3))
            self.assertEqual(cut['target_K'].shape,(3,3))
            a=current_inputs(cut,i,True)
            self.assertEqual(a[0].shape[0],1)
            self.assertEqual(a[1][:,0,0,0].tolist(),[max(0,4*i-4),4*i])
            for x,y in zip(a,current_inputs(d,i,True),strict=True):
                np.testing.assert_array_equal(x,y)
        for bad in (-1,10):
            with self.assertRaises(ValueError):prefix(d,bad)

    def test_frozen_tail_has_no_cross_time_channel(self):
        rng=torch.Generator().manual_seed(19)
        def r(*shape):return torch.randn(*shape,generator=rng)
        state=dict(weight=r(64,8),bias=r(64),a=r(2,6),b=r(8,2),gate=r(8),scale=r(8),shift=r(8))
        head=CachedTail(state)
        self.assertEqual(set(dict(head.named_parameters())),{'weight','bias','a','b'})
        x=dict(h=r(15,8),ff=r(15,6),noise=r(1,16,5,2,6))
        result=generate(head,x)
        small=[]
        for i in range(5):
            part=slice(3*i,3*i+3)
            y=x['noise'][:,:,i:i+1]
            small.append(y-unpatchify(head(x['h'][part],x['ff'][part]),y))
        torch.testing.assert_close(result,torch.cat(small,2))
        result.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()))

    def test_current_boundary_is_between_four_and_five(self):
        x=np.zeros((10,12,16,3),'uint8')
        y=x.copy()
        y[5:]=30
        m=errors(x,y,None,np.zeros(x.shape[:3],bool))
        self.assertEqual(m['reset_delta'],30)
        self.assertNotIn('boundary',m)
        self.assertNotIn('motion_mae',m)
        with self.assertRaises(ValueError):errors(x,y,None,np.ones((3,4),bool))

    def test_v16_is_never_a_five_latent_adapter(self):
        with tempfile.TemporaryDirectory() as path:
            f=Path(path)/'adapter.safetensors'
            cfg=config('v16')
            write_adapter(f,cfg,{'weight':torch.ones(1)})
            self.assertEqual(metadata(f),cfg)
            self.assertEqual(cfg['window_latents'],1)
            self.assertEqual(cfg['history'],'fixed_noise')
            self.assertNotEqual(cfg,config('v14-still'))


if __name__=='__main__':unittest.main()
