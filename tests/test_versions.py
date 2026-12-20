import unittest
import cv2
import numpy as np

from rvr.official.official_v12 import from_scene, resize, window
from rvr.live.refine_v11 import Refiner
from rvr.experiments.v11_cases import separate


def scene(n=38):
    poses=np.repeat(np.eye(4,dtype='f')[None],n,axis=0)
    poses[:,0,3]=np.arange(n)+10
    K=np.array([[70,0,32],[0,65,24],[0,0,1]],'f')
    x=np.full((n,48,64,3),140,np.uint8)
    return dict(K=K,target_K=K,c2w=np.repeat(np.eye(4,dtype='f')[None],n,axis=0),
                target_c2w=poses,warp=x,rgb=x.copy(),valid=np.ones(x.shape[:3],bool),
                motion=np.zeros(x.shape[:3],bool))


class RefinementTests(unittest.TestCase):
    def test_protect_edges_and_holes(self):
        d=scene(4)
        d['motion'][:,15:30,25:37]=True
        d['valid'][:,:,:10]=False
        x=d['rgb']-18
        y=Refiner().process(d,0,x)
        np.testing.assert_array_equal(x[:,:,:12],y[:,:,:12])
        np.testing.assert_array_equal(x[:,13:32,23:39],y[:,13:32,23:39])
        self.assertTrue((y[:,4:10,24:30]>x[:,4:10,24:30]).all())

    def test_no_future_or_window_reset(self):
        d=scene()
        x=np.random.default_rng(33).integers(112,150,size=d['warp'].shape,dtype=np.uint8)
        y=Refiner().process(d,0,x)
        f=Refiner()
        split=np.concatenate([f.process(d,0,x[:17]),f.process(d,17,x[17:])])
        np.testing.assert_array_equal(y,split)
        np.testing.assert_array_equal(f.process(d,0,x[:1]),y[:1])

    def test_near_camera_identity(self):
        d=scene(2)
        d['target_c2w']=d['c2w']
        d['target_depth']=np.full_like(d['valid'],6,dtype='f')
        y=Refiner().process(d,0,np.zeros_like(d['warp']))
        np.testing.assert_array_equal(y[:,5:-5,5:-5],d['rgb'][:,5:-5,5:-5])

    def test_reject_leakage(self):
        r={'filename':'ref.jpg'}
        with self.assertRaises(ValueError):separate(([r],[[r]]))


class BridgeTests(unittest.TestCase):
    def test_clip_anchor_poses_and_padding(self):
        d=from_scene(scene())
        self.assertEqual(d['pose'][0,0,3],0)
        for lo,hi,expected in [(0,17,[0,4,8,12,16]),(17,37,[20,24,28,32,36]),
                               (37,57,[37]*5)]:
            rgb,a,m,k,p=window(d,lo,hi)
            np.testing.assert_array_equal(p[:,0,3],expected)
            self.assertEqual(len(rgb),hi-lo)
        self.assertNotIn('rgb',d)
        self.assertNotIn('c2w',d)

    def test_scaled_calibration(self):
        d=resize(from_scene(scene()),(32,16))
        np.testing.assert_allclose(d['intr'][1],[35,65/3,16,8])
        self.assertEqual(d['warp'].shape,(38,16,32,3))
        with self.assertRaises(ValueError):resize(d,(128,128))


if __name__=='__main__':unittest.main()
