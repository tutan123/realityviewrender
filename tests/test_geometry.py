import unittest
import numpy as np

from rvr.core.geometry import project, window_rays, pack_masks


class GeometryTests(unittest.TestCase):
    def setUp(self):
        n,h,w = 17,16,32
        self.rgb = np.random.default_rng(23).integers(0,256,(n,h,w,3),dtype=np.uint8)
        self.depth = np.full((n,h,w),2.,dtype=np.float32)
        self.motion = np.zeros((n,h,w),dtype=bool)
        self.K = np.array([[20,0,16],[0,20,8],[0,0,1]],np.float32)
        self.pose = np.tile(np.eye(4,dtype=np.float32),(n,1,1))
        self.target = self.pose.copy()

    def render(self):
        return project(self.rgb,self.depth,self.motion,self.K,self.pose,self.K,self.target)

    def test_identity(self):
        rgb,valid,moving = self.render()
        np.testing.assert_array_equal(rgb,self.rgb)
        self.assertTrue(valid.all())
        self.assertFalse(moving.any())

    def test_translation(self):
        self.target[:,0,3] = .2
        rgb,valid,_ = self.render()
        self.assertTrue(valid[:,:,:-2].all())
        self.assertFalse(valid[:,:,-2:].any())
        np.testing.assert_array_equal(rgb[:,:,:-2],self.rgb[:,:,2:])

    def test_hole_filling(self):
        self.motion[0,0,1] = True
        self.depth[1:,0,:2] = 0
        rgb,v,m = self.render()
        self.assertTrue(m[0,0,1])
        self.assertFalse(v[1:,0,1].any())
        self.assertTrue(v[:6,0,0].all())
        self.assertFalse(v[6:,0,0].any())
        np.testing.assert_array_equal(rgb[1,0,0],self.rgb[0,0,0])
        np.testing.assert_array_equal(rgb[1,0,3],self.rgb[1,0,3])

    def test_collisions(self):
        self.target[:,0,3] = .2
        self.depth[:,1,7] = 1
        rgb,_,_ = self.render()
        np.testing.assert_array_equal(rgb[:,1,3],self.rgb[:,1,7])

    def test_masks(self):
        v = np.zeros_like(self.motion)
        v[0,3,1] = True
        self.motion[4,4,12] = True
        masks = pack_masks(v,self.motion)
        self.assertEqual(masks.shape,(1,512,5,2,4))
        self.assertEqual(masks.sum(),5)
        self.assertEqual(masks[0,256+3*64+4*8+4,1,0,1],1)

    def test_rays(self):
        self.target[:,0,3] = 1
        data = dict(K=self.K,target_K=self.K,c2w=self.pose,target_c2w=self.target,
                    valid=self.motion)
        rays = window_rays(data,0,[0,16],False)
        self.assertEqual(rays.shape,(1,30,6))
        self.assertTrue(np.allclose(rays[:,:26,:3],0))
        self.assertGreater(np.abs(rays[:,26:,:3]).max(),.5)
        np.testing.assert_allclose(np.linalg.norm(rays[...,3:],axis=-1),1,atol=1e-6)


if __name__ == '__main__':
    unittest.main()
