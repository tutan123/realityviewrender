import unittest
from unittest.mock import patch
import numpy as np

from rvr.geometry.geometry_v12 import Geometry, gaps, observed_depth, supported, visibility
from rvr.geometry.depth_v12 import lidar_grid


class ConditioningTests(unittest.TestCase):
    def test_nearer_occlusion_and_dynamic_unknown(self):
        z=np.array([5,15,0,0,10,15],dtype='f')
        alpha=np.array([1,1,1,1,1,0])
        was_moving=np.array([False,False,True,False,False,False])
        show=visibility(alpha,10,z,was_moving)
        np.testing.assert_array_equal(show,[False,True,False,True,True,False])

    def test_depth_units(self):
        z=np.array([0.,375,7.5,410,1212,1000000],dtype='f')
        np.testing.assert_allclose(observed_depth(z),[0,0,7.5,10,12,0])

    def test_outlier_respects_motion_and_thin_structures(self):
        z=np.full((18,18),20,'f')
        z[3,3]=5
        z[8,8]=5
        z[2:16,12]=7
        z[11,11]=np.nan
        m=np.zeros_like(z,bool)
        m[8,8]=True
        kept=supported(z,m)
        self.assertFalse(kept[3,3])
        self.assertTrue(kept[8,8])
        self.assertTrue(kept[4:14,12].all())
        self.assertFalse(kept[11,11])

    def test_gaps_stay_inside_original_holes(self):
        valid=np.ones((64,64),bool)
        valid[4,4]=False
        valid[30:60,20:45]=False
        fill=gaps(valid)
        self.assertTrue(fill[45,30])
        self.assertFalse(fill[4,4])
        self.assertFalse(fill[valid].any())

    def test_match_is_bounded_and_skips_no_overlap(self):
        g=Geometry(['gains'])
        src=np.full((16,16,3),70,np.uint8)
        ref=np.full(src.shape,155,'f')
        ok=np.ones(src.shape[:2],bool)
        self.assertEqual(g.balance('left',ref,src,ok).max(),85)
        np.testing.assert_array_equal(g.balance('left',ref,src,~ok),src)

    def test_masked_track_cannot_erase_a_nearer_object(self):
        labels=np.zeros((440,640),np.uint8)
        labels[220:380,:120]=1
        z=np.full_like(labels,6,'f')
        K=np.array([[706,0,320],[0,706,240],[0,0,1]],'f')
        D=np.array([[502,0,320],[0,502,184],[0,0,1]],'f')
        T=np.eye(4,dtype='f')
        T[2,3]=10
        motion=np.zeros((368,640),bool)
        motion[185:193,234:246]=True
        depth=np.full_like(motion,40,'f')
        depth[:,198:213]=5
        g=Geometry(['guard'])
        for i in range(3):
            if i==1:labels[:,:3]=0
            mask=g.protect(i,labels,z,K,T,D,depth,np.ones_like(motion),motion)
            if i<2:self.assertFalse(mask.any())
        self.assertTrue(mask.any())
        self.assertFalse(mask[motion].any())
        self.assertFalse(mask[:,198:213].any())

    def test_proxy_preserves_dynamic_and_closer_surfaces(self):
        g=Geometry(['proxy'])
        g.mesh=object()
        h,w=24,32
        positive=np.ones((h,w),bool)
        g.candidates=[(1,2.,6.,positive,positive)]
        im=np.full((h,w,3),120,'f')
        depth=np.full((h,w),20,'f')
        depth[:,:5]=3
        motion=np.zeros((h,w),bool)
        motion[4:8,8:24]=True
        keep=motion|(depth<10)
        rgba=np.full((h,w,4),230,np.uint8)
        with patch('rvr.live.ego_overlay.draw',return_value=(rgba,np.full_like(depth,10))):
            mask=g.proxy_layer(im,positive.copy(),motion,depth,np.eye(4))
        np.testing.assert_array_equal(mask,~keep)
        self.assertTrue((im[keep]==120).all())
        self.assertTrue((depth[mask]==10).all())
        self.assertTrue(motion[mask].all())

    def test_ego_is_not_marked_as_missing_or_proxy(self):
        g=Geometry(['ego','proxy'])
        g.mesh=object()
        size=(10,14)
        mask=np.ones(size,bool)
        z=np.zeros(size,'f')
        im=np.zeros(size+(3,),'f')
        rgba=np.zeros(size+(4,),np.uint8)
        rgba[:3,:,3]=255
        with patch.object(g,'protect',return_value=mask.copy()), \
             patch('rvr.live.ego_overlay.draw',return_value=(rgba,np.ones(size,'f'))), \
             patch('rvr.live.ego_overlay.plane',return_value=np.ones_like(im)):
            g.finish(0,im,mask.copy(),~mask,z,None,None,None,None,None,None)
        np.testing.assert_array_equal(g.guard[0],~g.ego[0])
        self.assertFalse(g.proxy[0].any())
        self.assertEqual(int((z>0).sum()),3*size[1])

    def test_lidar_nearest_return_wins(self):
        points=np.array([[0,0,12],[0,0,6],[1,1,-4],[200,0,5]],'f')
        grid=lidar_grid(points,np.eye(4),np.eye(3),(10,10))
        self.assertEqual(grid[0,0],6)
        self.assertEqual(np.count_nonzero(grid),1)


if __name__=='__main__':unittest.main()
