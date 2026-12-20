import unittest
import numpy as np
import cv2
from tempfile import TemporaryDirectory
from pathlib import Path
from rvr.geometry.road_cameras import radial_grid,rectify,board_pair,board_maps
from rvr.geometry.road_view import chase,scatter,pose
from rvr.geometry.road_motion import vehicle_poses,intrinsic,fit_scale
from rvr.geometry.scene_features import BoxTracks

class RoadTests(unittest.TestCase):
    def test_stationary_and_outlier_rejection(self):
        d=np.array([0.,.1]+[2.]*14+[12.])
        self.assertEqual(fit_scale(np.ones_like(d),d),2.)
        with self.assertRaises(ValueError):
            fit_scale(np.zeros_like(d),d)
        with self.assertRaises(ValueError):
            fit_scale(np.ones(20),np.r_[np.ones(10),np.ones(10)*3])

    def test_rigid_rig(self):
        T=vehicle_poses([0.,2.,2.],[0.,0.,np.pi/2])
        np.testing.assert_allclose(T[1,:3,3],[0,0,2])
        np.testing.assert_allclose(T[2,:3,3],[2**.5,0,2+2**.5],atol=1e-5)
        A=pose(0,1.37,.7)
        B=chase('public',.4)
        for t in T:
            np.testing.assert_allclose(np.linalg.inv(t@A)@(t@B),np.linalg.inv(A)@B,atol=2e-6)

    def test_historical_foreground(self):
        im=np.zeros((368,640,3),'f');zb=np.full((368,640),1e6,'f')
        m=np.zeros(zb.shape,bool)
        def point(v,d,dyn,age):
            scatter(np.full((1,1,3),v,'uint8'),np.array([[d]],'f'),np.array([[dyn]],bool),
                    np.eye(4,dtype='f'),np.eye(3,dtype='f'),im,zb,m,age)
        point(80,3,True,1)
        self.assertEqual(im.max(),0)
        point(70,20,True,0)
        point(20,3,False,1)
        self.assertEqual(im[184,320,0],70)
        self.assertTrue(m[184,320])
        point(9,4,False,0)
        self.assertFalse(m[184,320])

    def test_track_reorder(self):
        t=BoxTracks()
        a=np.array([[3,2,14,19],[42,41,70,68]],'f')
        self.assertEqual(t.update(1,a),[1,2])
        self.assertEqual(t.update(2,a[::-1]+1),[2,1])
        t.update(3,[])
        self.assertEqual(t.update(4,a+3),[1,2])

    def test_radial(self):
        y,x=np.indices((480,640))
        checker=((y//14+x//14)%2).astype('uint8')[None]
        np.testing.assert_array_equal(rectify(checker,radial_grid(0)),checker)
        u,v=radial_grid(-.14)
        r=((u-320)**2+(v-240)**2)/(320*320)
        np.testing.assert_allclose((u-320)/(1-.14*r)+320,x,atol=.0002)

    def test_synthetic_rig(self):
        K=intrinsic(620.)
        checker=((np.indices((7,10)).sum(0)%2)*255).astype('uint8')
        board=cv2.resize(checker,(800,560),interpolation=cv2.INTER_NEAREST)
        pts=np.array([[0,0,0],[.4,0,0],[.4,.28,0],[0,.28,0]],'f')
        src=np.array([[0,0],[800,0],[800,560],[0,560]],'f')
        with TemporaryDirectory() as temp:
            a=Path(temp)/'front';b=Path(temp)/'other'
            a.mkdir();b.mkdir()
            for i in range(13):
                r=np.array([.24*np.sin(i),.28*np.cos(i),.08*np.cos(2*i)])
                for folder,shift in [(a,0.),(b,-.10)]:
                    t=np.array([-.14+shift+.045*np.sin(.6*i),-.14+.04*np.cos(i),.92+.012*i])
                    q=cv2.projectPoints(pts,r,t,K,None)[0].reshape(4,2)
                    img=cv2.warpPerspective(board,cv2.getPerspectiveTransform(src,q),(640,480),borderValue=155)
                    cv2.imwrite(str(folder/f'{i}.png'),img)
            data=board_pair(a,b,.04)
            print('Synthetic rig RMS',data['rms'],'baseline',np.linalg.norm(data['t']))
            self.assertLess(data['rms'],.9)
            self.assertLess(abs(np.linalg.norm(data['t'])-.1),.012)
            self.assertEqual(board_maps(data,1)[0].shape,(480,640))

if __name__=='__main__':unittest.main()
