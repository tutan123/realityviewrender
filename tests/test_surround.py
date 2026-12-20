import unittest
import numpy as np
import cv2
from rvr.evaluation.check_drive import metrics,offset
from rvr.data.sync_public import indices
from rvr.geometry.road_cameras import rig_yaw_check
from rvr.geometry.road_motion import rolling_scale,history_poses,vehicle_poses
from rvr.geometry.surround import associate,excluded,match_edges,RearBlend,contact_depth

class SurroundTests(unittest.TestCase):
    def test_sync_and_missing(self):
        maps={'front':set(range(300)),'side':set(range(300))-{72}}
        seq=indices(maps,2,37)
        self.assertEqual(len(seq),55)
        self.assertEqual(seq[18],71)
        self.assertTrue((np.diff(seq)>0).all())
        with self.assertRaises(ValueError):indices(maps,0,37)
        with self.assertRaises(ValueError):indices(maps,2,38)

    def test_handoff(self):
        a=np.zeros((3,350,200),'uint16')
        b=a.copy()
        for i in range(3):
            a[i,230:310,130+25*i:]=4
            b[i,230:310,:20+30*i]=9
        labels={'front':a,'right_pillar':b}
        frames={k:np.zeros((*a.shape,3),'uint8') for k in labels}
        links=associate(frames,labels)
        self.assertEqual(len(links),1)
        self.assertEqual(links[0]['switch'],1)
        self.assertEqual(list(excluded(links,0,'right_pillar')),[9])
        self.assertEqual(list(excluded(links,1,'front')),[4])
        self.assertEqual(list(excluded(links,3,'front')),[])
        frames['front'][:,:,:,0]=180
        self.assertFalse(associate(frames,labels))

    def test_assignment_unique(self):
        a={i:(4000-800*i,np.zeros(3),70) for i in range(3)}
        b={i:(1200+900*i,np.zeros(3),70) for i in range(3)}
        self.assertEqual(len(match_edges({1:a,2:a},{4:b})),1)
        self.assertFalse(match_edges({1:b},{2:a}))

    def test_contact_prior_is_local(self):
        z=np.zeros((440,100),'f')
        labels=np.zeros_like(z,dtype='uint16')
        labels[220:310,:40]=4
        z[labels==4]=3.
        z[255,22]=12.
        z[255,61]=7.
        links=[dict(camera='right_pillar',overlap=[18,19],pillar=4)]
        before=z.copy()
        contact_depth(z,labels,links,'left_pillar',18)
        contact_depth(z,labels,links,'right_pillar',17)
        np.testing.assert_array_equal(z,before)
        contact_depth(z,labels,links,'right_pillar',18)
        self.assertTrue(3.<z[240,20]<3.61)
        self.assertLess(z[255,22],4.1)
        self.assertEqual(z[255,61],7.)

    def test_rear_blend(self):
        im=np.full((20,20,3),130,'f')
        mask=np.ones((20,20),bool)
        mask[0]=False
        valid=np.ones_like(mask)
        valid[-1]=False
        src=np.full(im.shape,90,'uint8')
        src[0]=0
        b=RearBlend()
        b.apply(im,src,valid,mask,np.zeros(mask.shape),np.full(mask.shape,-4.))
        self.assertTrue(valid.all())
        np.testing.assert_allclose(im,130)
        self.assertEqual(b.errors,[(40.,0.)])

    def test_rolling_uses_only_past_and_keeps_anchor(self):
        v=np.ones(60)
        d=np.r_[np.full(25,2.),np.full(35,1.85)]
        scale=rolling_scale(v,d)
        self.assertEqual(scale[25],2.)
        self.assertLess(scale[-1],1.88)
        d[30:]=1.
        np.testing.assert_array_equal(scale[:31],rolling_scale(v,d)[:31])
        v[20:]=np.nan
        self.assertTrue(np.isfinite(rolling_scale(v,d)).all())
        world=vehicle_poses(np.r_[0,d],np.zeros(61))
        track=history_poses(world,scale)
        np.testing.assert_allclose(track[18],np.eye(4))
        np.testing.assert_allclose(np.diff(track[:,2,3]),d/scale,atol=.00001)

    def test_circular_rig(self):
        angles=np.array([[179,-179,178,-178,180],[63,-154,-162,-166,-131]])
        self.assertTrue(rig_yaw_check(['back'],angles[:1].T)['back']['consistent'])
        self.assertFalse(rig_yaw_check(['back'],angles[1:].T)['back']['consistent'])

    def test_lane_sign_and_seams(self):
        a=np.zeros((368,640,3),'uint8')
        cv2.line(a,(291,170),(248,254),(0,190,250),4)
        self.assertAlmostEqual(offset(a,np.roll(a,3,axis=1)),3,places=3)
        self.assertTrue(np.isnan(offset(a,a*0)))
        row=metrics([0]*17+[3]*20+[5]*20)
        self.assertEqual(row['window_change_px']['valid'],2)
        self.assertEqual(row['window_change_px']['abs_median'],2.5)
        self.assertEqual(row['interior_change_px']['abs_max'],0)

if __name__=='__main__':unittest.main()
