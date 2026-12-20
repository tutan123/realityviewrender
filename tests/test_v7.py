"""Synthetic regression tests for V7, without videos, network or model weights."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np

from rvr.evaluation.eval_drive import (aligned,detection_summary,flow_l1,pose_errors,report,
                        static_pairs,timing,transitions)
from rvr.geometry.motion_calibration import fit,project,rig
from rvr.geometry.vehicle_handoff import Surface,fill_surface,robust_line
from rvr.geometry.road_view import pose,prepare


class Diagnostics(unittest.TestCase):
    def test_disjoint_detection_runs(self):
        b=[20,20,40,40]
        data=detection_summary([[b],[b],[],[b,b],[b]],[0,5,0,0,60,60])
        self.assertEqual(data['no_detection'],1)
        self.assertEqual(data['multiple'],1)
        self.assertEqual(data['multiple_nested'],1)
        separate=detection_summary([[b,[41,20,54,40]]],[0,1,0,0,60,60])
        self.assertEqual(separate['multiple_nested'],0)
        self.assertEqual(data['consecutive_box_iou']['count'],1)
        self.assertEqual(data['consecutive_box_iou']['median'],1)

    def test_clocks(self):
        d=timing([0,.1,.2],[.04,np.nan,.28])
        self.assertEqual(d['capture_to_display_ms']['median'],60)
        self.assertEqual(d['dropped'],1)
        with self.assertRaises(ValueError):timing([0,1],[.1,.5])
        with self.assertRaises(ValueError):timing([.1,.1],[.3,.4])

    def test_pose_rebase(self):
        poses=np.tile(np.eye(4),(3,1,1))
        poses[:,2,3]=np.arange(3)
        shifted=pose(3,1,-8,.2)@poses
        self.assertLess(pose_errors(poses,shifted)['translation_m']['p95'],1e-5)
        shifted[2,0,3]+=2
        self.assertGreater(pose_errors(poses,shifted)['translation_m']['p95'],1.5)

    def test_mismatched_pose_rejected(self):
        data={key:np.array([1]) for key in ('rgb','K','target_K','c2w','target_c2w','valid','motion','warp')}
        aligned(data,data)
        with self.assertRaisesRegex(ValueError,'target_c2w'):
            aligned(dict(data,target_c2w=np.array([2])),data)

    def test_flow_mask_and_boundaries(self):
        img=np.random.default_rng(1).integers(0,256,(96,160,3),dtype='uint8')
        valid=np.ones((2,96,160),bool)
        valid[1,:,:50]=False
        xy,ok=next(static_pairs([img,img],valid))
        self.assertFalse(ok[:,:50].any())
        self.assertLess(flow_l1(img,img,xy,ok),.01)
        self.assertTrue(np.isnan(flow_l1(img,img,xy,ok&False)))
        d=transitions(np.arange(56),[17,37])
        self.assertEqual(d['boundary']['median'],26)
        self.assertEqual(d['interior']['count'],54)

    def test_empty_metrics_and_escaping(self):
        with TemporaryDirectory() as temp:
            p=Path(temp)/'report'
            report(dict(rows=[dict(scene='<unsafe>')]),p)
            self.assertNotIn('<unsafe>',p.with_suffix('.html').read_text(encoding='utf-8'))
            self.assertEqual(json.loads(p.with_suffix('.json').read_text())['rows'][0]['scene'],'<unsafe>')


class Handoff(unittest.TestCase):
    def setUp(self):
        link=dict(camera='right_pillar',front=3,pillar=4,overlap=[20,21])
        self.car=Surface(link,10,3.,8.,.01,-.16,2.,np.ones((6,6,3),'f'),
                         np.ones((6,6),'f')*8,np.eye(3))
        self.empty=np.zeros((440,640),'uint8')

    def test_occlusion_expiry_and_curve(self):
        observed=self.empty.copy()
        observed[240:320,-80:]=3
        motion=self.car.translation
        self.assertIsNotNone(motion(14,observed,self.empty,0))
        self.assertIsNone(motion(14,self.empty,self.empty,0))
        self.assertIsNone(motion(14,observed,self.empty,.09))
        self.assertIsNone(motion(47,observed,self.empty,0))
        self.assertIsNone(motion(14,np.roll(observed,-150,axis=1),self.empty,0))

    def test_pillar_updates_link_only(self):
        labels=self.empty.copy()
        labels[255:290,:90]=4
        labels[230:270,350:500]=6
        z=np.full(labels.shape,3.,'f')
        delta=self.car.translation(24,self.empty,labels,0)
        self.assertIsNotNone(delta)
        self.car.pillar_depth(delta,labels,z)
        self.assertTrue(np.all(z[labels!=4]==3))
        self.assertTrue(np.any(z[labels==4]!=3))

    def test_foreground_and_other_track_protected(self):
        im=np.zeros((6,6,3),'f')
        valid=np.zeros((6,6),bool)
        moving=valid.copy()
        moving[:5]=True
        same=moving.copy()
        same[0]=False
        z=np.full((6,6),20.,'f')
        z[5,0]=2
        reused=valid.copy()
        def scatter(img,depth,seg,tf,K,texture,buffer,mask,age):
            texture[:]=img
            buffer[:]=depth
            mask[:]=True
        def run(owner):
            return fill_surface(self.car,(0,0),np.eye(4),im,valid,moving,z,scatter,
                                lambda *args:None,owner,reused)
        self.assertEqual(run(np.zeros_like(valid)),0)
        self.assertEqual(run(same),29)
        self.assertFalse(reused[0].any())
        self.assertFalse(reused[5,0])
        self.assertEqual(run(same),0)

    def test_robust_velocity(self):
        frames=np.arange(14)
        depth=9.-.2*frames
        depth[5]=32
        self.assertAlmostEqual(robust_line(frames,depth)[1],-.2)

    def test_only_linked_fringe_can_be_masked(self):
        im=np.ones((8,8,3),'f')
        valid=np.ones((8,8),bool)
        same=np.zeros_like(valid)
        same[1:7,:7]=True
        moving=valid.copy()
        z=np.full((8,8),8.,'f')
        reused=np.zeros_like(valid)
        def scatter(img,depth,seg,tf,K,texture,buffer,mask,age):
            texture[1:7,1:7]=img
            buffer[1:7,1:7]=depth
            mask[1:7,1:7]=True
        fill_surface(self.car,(0,0),np.eye(4),im,valid,moving,z,scatter,
                     lambda *args:None,same,reused)
        self.assertTrue(np.all(~valid[1:7,0]))
        self.assertTrue(valid[~same].all())
        self.assertTrue(moving[~same].all())
        self.assertEqual(reused.sum(),36)

    def test_bad_camera_combinations(self):
        with self.assertRaises(ValueError):prepare(Path('.'),'private','da3',no_pillars=True)
        with self.assertRaises(ValueError):prepare(Path('.'),'public','da3',handoff=True)


class RoadCalibration(unittest.TestCase):
    def test_reject_low_support(self):
        self.assertFalse(fit([],rig(720)['front'],10)['accepted'])

    def test_fit_known_motion(self):
        rng=np.random.default_rng(32)
        cam=rig(700)['front']
        samples=[]
        actual=np.array([.04,.018,-.01])
        for i in range(30):
            u=rng.uniform([130,300],[500,390],size=(15,2))
            rel=pose(.12*np.cos(i),0,-1.1,.022*np.sin(i)).astype(float)
            transform=np.repeat(rel[None],len(u),axis=0)
            q=project(u,transform,cam,actual)
            samples.extend((i,x,y,rel) for x,y in zip(u,q))
        r=fit(samples,cam,20)
        self.assertTrue(r['accepted'],r)
        self.assertAlmostEqual(r['candidate_focal_px'],728,places=2)
        self.assertAlmostEqual(r['yaw_delta_deg'],np.degrees(actual[1]),places=3)
        # If later frames demand the original camera, the fit must not pass.
        stationary=[(i,x,project(x[None],m[None],cam,np.zeros(3))[0],m) if i>=20
                    else (i,x,y,m) for i,x,y,m in samples]
        self.assertFalse(fit(stationary,cam,20)['accepted'])

    def test_straight_ground_flow(self):
        cam=rig(700)['front']
        point=np.array([[390,240+1.37*70]])
        # A point 1 m to the right and 10 m ahead of the lens, after driving 3 m.
        q=project(point,pose(0,0,-3)[None],cam,np.zeros(3))
        np.testing.assert_allclose(q,[[420,377]],atol=1e-5)


if __name__=='__main__':
    unittest.main()
