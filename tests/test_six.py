"""CPU checks for projection cache integrity and the independent evaluation protocol."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from rvr.evaluation.edge_check import counts,metrics
from rvr.evaluation.motion_audit import audit
from rvr.data.six_depth import check,sources
from rvr.data.six_masks import union
from rvr.evaluation.six_eval import refs
from tests.test_versions import scene
from rvr.official.v15 import scene_data


class SixViewTests(unittest.TestCase):
    def test_holdout_replaces_front_and_retains_lidar(self):
        rows=[dict(token=str(i)) for i in range(8)]
        self.assertEqual(sources(rows,False),rows[:7])
        self.assertEqual(sources(rows,True),[rows[-1],*rows[1:7]])
        for position in (0,1):
            with self.assertRaises(ValueError):
                sources(rows[:-1]+[rows[position]],True)

    def test_stale_depth_rejected(self):
        rows=[dict(token=str(i)) for i in range(7)]
        z=np.zeros((6,294,504),'f')
        data=dict(ids=[r['token'] for r in rows],depth=z,confidence=z,intrinsics=np.tile(np.eye(3),(6,1,1)))
        check(data,rows)
        with self.assertRaises(ValueError):check(data,rows[::-1])
        with self.assertRaises(ValueError):check(dict(data,confidence=z[:1]),rows)
        data['intrinsics'][0,2,0]=np.nan
        with self.assertRaises(ValueError):check(data,rows)

    def test_instances_and_two_thresholds(self):
        masks=torch.zeros(4,1,2,3)
        masks[:,0,0,0]=.49
        for i in range(3):masks[i,0,1,i]=.5
        masks[3,0,0,1]=1
        p=dict(scores=torch.tensor([.5,.49,.9,.9]),labels=torch.tensor([3,1,9,2]),masks=masks)
        np.testing.assert_array_equal(union(p),np.array([[0,1,0],[1,0,0]],bool))
        p['scores'].zero_()
        self.assertFalse(union(p).any())

    def test_reference_calibration_tracks_resizing(self):
        orig=dict(rgb=np.full((2,8,8,3),123,'uint8'),K=np.tile(np.eye(3),(2,1,1)),c2w=np.zeros((2,4,4)),
                  target_c2w=np.tile(np.eye(4),(2,1,1)))
        x=refs(dict(valid=np.ones((2,2,4),bool)),orig)
        np.testing.assert_allclose(x['K'][0],np.diag([.5,.25,1]))
        self.assertEqual(x['rgb'].shape,(2,2,4,3))
        self.assertTrue((x['rgb']==123).all())
        self.assertIs(x['c2w'],orig['c2w'])

    def test_mask_alignment_and_values(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'s.npz'
            x=scene(2)
            x['motion']=np.asarray(x['motion'],dtype='uint8')
            np.savez(path,**x)
            scene_data(path)
            x['motion'][-1,-1,-1]=2
            np.savez(path,**x)
            with self.assertRaisesRegex(ValueError,'Nonbinary'):scene_data(path)
            x['motion']=x['valid'][:1]
            np.savez(path,**x)
            with self.assertRaisesRegex(ValueError,'Misaligned'):scene_data(path)

    def test_edge_counts_require_matching_positions(self):
        a=np.zeros((40,40,3),np.uint8)
        a[:,10:20]=255
        self.assertEqual(metrics(counts(a,a))['f1'],1.)
        self.assertEqual(metrics(counts(np.roll(a,4,axis=1),a))['f1'],0.)
        self.assertEqual(metrics(counts(a*0,a*0))['f1'],0.)
        with self.assertRaises(ValueError):counts(a,a[:20])

    def test_temporal_check_skips_gaps(self):
        data=np.zeros((6,48,80,3),'uint8')
        times=np.array([0.,.4,20.,20.4,40.,40.4])
        with patch('rvr.evaluation.motion_audit.pair',return_value=(10,[1.,3.])):
            parts=audit(data,data,times)
            self.assertEqual(sum(p['excluded_gaps'] for p in parts),2)
            self.assertEqual([p['median_px'] for p in parts],[2.,2.,2.])
        with self.assertRaises(ValueError):audit(data,data,times[::-1])
        with self.assertRaisesRegex(ValueError,'No common'):audit(data,data,times)


if __name__=='__main__':unittest.main()
