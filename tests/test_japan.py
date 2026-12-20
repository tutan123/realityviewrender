"""CPU regressions for Japan benchmark pairing and separation of references."""
import unittest
from unittest.mock import patch
import numpy as np

from rvr.official.japan_official import input_sample, cases
from rvr.evaluation.japan_scores import enhanced, select, means, cv2_mean_error
from rvr.media.japan_media import grid
from tests.test_versions import scene


class JapanTests(unittest.TestCase):
    def test_two_views_share_seed(self):
        pairs=list(cases(['1341','2144']))
        self.assertEqual(pairs[0],('jp1341',58341))
        self.assertEqual(pairs[1],('jp1341-front',58341))
        self.assertEqual(pairs[2][1],pairs[3][1])
        self.assertNotEqual(pairs[1][1],pairs[2][1])

    def test_original_no_front_rgb(self):
        d=scene(37)
        d['rgb'][:]=99
        sample=input_sample(d)
        self.assertIsNone(sample['history_video'])
        self.assertNotIn('rgb',sample)
        np.testing.assert_array_equal(sample['point_cloud_video'],d['warp'])
        self.assertFalse(np.shares_memory(sample['point_cloud_video'],d['rgb']))
        np.testing.assert_allclose(sample['target_cam_c2w'][0],np.eye(4))
        self.assertEqual(sample['target_intrinsics'].shape,(37,4))
        self.assertEqual(sample['point_cloud_alpha_mask'].dtype,bool)
        self.assertEqual(len(select(d,4)['warp']),10)

    def test_static_support_only(self):
        x=np.zeros((2,32,48,3),np.uint8)
        y=x+50
        y[:,2:10]=7
        keep=np.zeros(x.shape[:3],bool)
        keep[:,2:10]=True
        self.assertEqual(cv2_mean_error(x,y,keep),7.)

    def test_rgb_refinement_never_reads_scoring_target(self):
        d=scene(3)
        a=enhanced(d,d['warp'],True)
        d['reference']=np.zeros_like(a)
        b=enhanced(d,d['warp'],True)
        np.testing.assert_array_equal(a,b)

    def test_missing_aggregate_metrics(self):
        self.assertEqual(means([dict(a=1,b=None),dict(a=3,b=None)]),dict(a=2.))

    def test_sparse_video_uses_matching_time_indices(self):
        a=np.zeros((37,32,48,3),np.uint8)
        a[:]=np.arange(37,dtype='uint8')[:,None,None,None]
        def read(file,**kw):
            return a[::4] if file.name=='v14.npy' else a
        with patch('rvr.media.japan_media.np.load',side_effect=read),patch('rvr.media.japan_media.TAGS',['jp1341']),patch(
                'rvr.media.japan_media.label',side_effect=lambda x,cap:x):
            sequence=list(grid('short',['official2','v10','dmd','v14']))
        self.assertEqual(len(sequence),10)
        for i,x in enumerate(sequence):
            self.assertTrue(np.all(x==4*i))
