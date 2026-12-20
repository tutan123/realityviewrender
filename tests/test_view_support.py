import unittest
import tempfile
from pathlib import Path
import numpy as np
from rvr.geometry.view_support import distant_fill,load_moge,moge_geometry,refine_boundaries
from rvr.geometry.road_motion import intrinsic

class ViewSupportTests(unittest.TestCase):
    def test_no_reflection_at_both_edges(self):
        # Rays on either side used to mirror the visible part of a car into the sky.
        frame=np.full((440,640,3),190,np.uint8)
        z=np.full((440,640),200,'f')
        dynamic=np.zeros_like(z,bool)
        dynamic[71,301]=True
        z[70,64]=5
        rays=np.array([[[u-320,70.5-240,1] for u in (-1,0,63.7,300.5,500,641)]],'f')
        mask=np.zeros((1,6),bool)
        mask[0,4]=True
        output=np.zeros((1,6,3),'f')
        output[0,4]=24
        self.assertEqual(distant_fill(output,mask,rays,frame,z,dynamic,1.),(1,2))
        np.testing.assert_array_equal(mask,[[False,True,False,False,True,False]])
        np.testing.assert_array_equal(output[0,:,0],[0,190,0,0,24,0])

    def test_depth_ids_and_missing_pixels(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'z.npz'
            z=np.full((2,480,640),10.,'f')
            z[0,0,0:4]=[np.inf,np.nan,-1.,0.]
            np.savez(path,indices=[0,2],depth=z)
            with self.assertRaises(ValueError):load_moge(path,2)
            np.savez(path,indices=[0,1],depth=z)
            inv=load_moge(path,2)
            self.assertTrue(np.isfinite(inv).all())
            self.assertEqual(inv.shape,(2,440,640))
            depth,fraction=moge_geometry(inv,np.full_like(inv,70),np.zeros_like(inv,bool),intrinsic(700.))
            self.assertLess(fraction,1.)
            np.testing.assert_array_equal(depth[0,0,:4],[70]*4)

    def test_contours_do_not_change_flat_or_moving_regions(self):
        base=np.full((440,640),12.,'f')
        z=base*1.25
        valid=np.ones_like(base,bool)
        dynamic=~valid
        np.testing.assert_allclose(refine_boundaries(base,z,valid,dynamic),base)
        z[:,320:]=8.
        dynamic[:100]=True
        valid[100:140]=False
        result=refine_boundaries(base,z,valid,dynamic)
        np.testing.assert_allclose(result[:140],base[:140])
        np.testing.assert_allclose(result[320:],base[320:])
        np.testing.assert_allclose(result[:,:200],base[:,:200])
        self.assertLess(result[180,320],12)
        self.assertGreater(result[180,319],12)

if __name__=='__main__':unittest.main()
