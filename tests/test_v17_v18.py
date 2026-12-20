import unittest
import numpy as np
from unittest.mock import Mock
from rvr.live.v17_live import Latest,inputs,transport
from rvr.live.v18_detail import combine,restore,hybrid,mix_visible,missing_surface
from rvr.geometry.v18_tracks import Observation,associate,assign,evaluate,unambiguous


class ReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_pending_job_and_deliver_last_even_after_close(self):
        queue=Latest()
        queue.put(0,'first')
        self.assertEqual(await queue.get(),'first')
        queue.put(2,'stale')
        queue.put(4,'latest')
        with self.assertRaises(ValueError):queue.put(3,'older')
        queue.close()
        self.assertEqual(await queue.get(),'latest')
        self.assertIsNone(await queue.get())
        self.assertEqual(queue.dropped,1)

    def test_start_padding_has_no_future_and_latest_is_not_quantized(self):
        rig=Mock()
        for size in (1,2,3,5,11,13):
            end=size-1
            data=inputs([dict(t=i) for i in range(size)],rig)
            np.testing.assert_array_equal(data['t'][::4],[max(end-i,0) for i in (12,8,4,0)])

    def test_expired_background_is_not_reused_or_propagated(self):
        mask=np.zeros((64,64),bool)
        mask[8:56,8:56]=True
        im=np.zeros((64,64,3),'uint8')
        im[mask]=128
        obs=dict(warp=im,valid=mask,motion=~mask)
        for age,dist in [(.56,2),(-.1,2),(.2,20)]:
            old=object()
            np.testing.assert_array_equal(transport(None,obs,old,dist,age)[0],im)
            x,w=transport(None,obs,old,dist,age,True)
            self.assertEqual(w,0.)
            np.testing.assert_array_equal(x[mask],im[mask])
            self.assertTrue(x[~mask].any())

    def test_static_transport_rejects_changed_foreground(self):
        from rvr.live.causal_road import PlanarRig
        rig=PlanarRig()
        valid=np.ones_like(rig.X,bool)
        live=np.full((*valid.shape,3),90,'uint8')
        obs=dict(warp=live,valid=valid,motion=~valid)
        old=(live+40,live,valid)
        out,blend=transport(rig,obs,old,0.,.2)
        self.assertGreater(blend,0)
        self.assertTrue((out>=live).all())
        obs['motion']=valid
        np.testing.assert_array_equal(transport(rig,obs,old,0.,.2)[0],live)
        obs['motion']=~valid
        np.testing.assert_array_equal(transport(rig,obs,(live+80,live+80,valid),0.,.2)[0],live)


class DetailTests(unittest.TestCase):
    def test_holes_never_borrow_invalid_rgb(self):
        rng=np.random.default_rng(1729)
        x,f,w=[rng.integers(0,256,(64,96,3),dtype='uint8') for _ in range(3)]
        valid=rng.random(x.shape[:2])>.1
        motion=rng.random(valid.shape)>.8
        y=w.copy()
        y[~valid]=0
        for op in (lambda a:restore(x,a,valid,motion)[0],lambda a:hybrid(x,f,a,valid,motion),
                   lambda a:missing_surface(a,valid),lambda a:mix_visible(x,a,valid)):
            np.testing.assert_array_equal(op(w),op(y))
        np.testing.assert_array_equal(hybrid(x,f,w,valid,motion)[~valid],combine(x,f)[~valid])
        np.testing.assert_array_equal(restore(x,w,valid,motion)[0][~valid],x[~valid])
        np.testing.assert_array_equal(mix_visible(x,w,valid),np.where(valid[:,:,None],np.round(.5*w+.5*x),x))
        np.testing.assert_array_equal(combine(x,x),x)

    def test_no_evidence_means_no_measurement(self):
        x=np.zeros((32,48,3),'uint8')
        v=np.zeros(x.shape[:2],bool)
        np.testing.assert_array_equal(restore(x,x+120,v,v)[0],x)
        np.testing.assert_array_equal(missing_surface(x,v),x)
        with self.assertRaises(ValueError):restore(x,x,v,v,strength=2)


class IdentityTests(unittest.TestCase):
    def test_strict_links_require_margin_on_both_sides(self):
        self.assertFalse(unambiguous(np.array([[.3,.5]])))
        self.assertFalse(unambiguous(np.array([[.7],[.5]])))
        self.assertEqual(unambiguous(np.array([[.2,5.],[5.,2.]])),[(0,0)])
        self.assertEqual(unambiguous(np.array([[.4]])),[(0,0)])

    def obs(self,cam,x):
        return Observation(np.array([x,0,0]),cam,np.array([10,10,30,30]),5)

    def test_link_survives_camera_switch_and_never_a_blind_frame(self):
        a=self.obs(0,1)
        b=self.obs(1,1.5)
        frames=[([a],[[('gt',a.box)],[]]),([b],[[],[('gt',b.box)]])]
        self.assertEqual(evaluate(frames,False)['retained'],0)
        self.assertEqual(evaluate(frames,True)['retained'],1)
        state,n=associate([a],[],0)
        state,n=associate([],state,n)
        associate([b],state,n)
        self.assertNotEqual(a.track,b.track)

    def test_camera_overlap_and_exclusivity(self):
        a,b,c=self.obs(0,0),self.obs(1,1),self.obs(1,2)
        associate([a,b,c],[],0)
        self.assertEqual(a.track,b.track)
        self.assertNotEqual(a.track,c.track)
        self.assertEqual(len(assign(np.array([[0.,.9],[.9,9.]]),1)),2)
        self.assertFalse(assign(np.empty((2,0)),1))
