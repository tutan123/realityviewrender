import json
from pathlib import Path
import unittest
import numpy as np
from rvr.experiments.audit_replay import context
from rvr.experiments.audit_stats import temporal


class ChainAuditTests(unittest.TestCase):
    def test_context_uses_no_future_and_keeps_calibration(self):
        ids=np.arange(37)
        k=np.eye(3)
        d=dict(valid=ids,warp=ids,target_K=k,K=np.repeat(k[None],37,axis=0))
        for t in (0,1,3,12,13,36):
            batch=context(d,t)
            self.assertEqual(batch['K'].shape,(13,3,3))
            self.assertIs(batch['target_K'],k)
            np.testing.assert_array_equal(batch['warp'][::4],np.maximum(0,np.arange(t-12,t+1,4)))
        for i in (-1,37):
            with self.assertRaises(ValueError):context(d,i)

    def test_five_phase_signal_with_black_background(self):
        frames=np.zeros((37,192,320,3),'uint8')
        self.assertEqual(temporal(frames)['full'],0)
        frames[4::5,:,:,0]=200
        s=temporal(frames)
        self.assertEqual(s['saturation'],[0.,0.,0.,0.,100.])
        self.assertEqual(np.argmax(s['by_phase']),4)
        with self.assertRaises(ValueError):temporal(frames[:-1])

    def test_inventory_is_complete(self):
        m=json.loads(Path('benchmarks/audit.json').read_text())['model']
        self.assertEqual(sum(r['n'] for r in m['rows']),951)
        self.assertEqual(sum(r['count'] for r in m['rows']),m['before'])
        self.assertEqual(sum(r['count'] for r in m['rows'] if r['action']!='fold'),m['after'])
        self.assertEqual(sum(np.prod(v) for v in m['adapter'].values()),266304)

    def test_projection_and_publication(self):
        rows=json.loads(Path('benchmarks/audit-projection.json').read_text())
        self.assertEqual([r['frame'] for r in rows],[12,17,20,21,22,25,29])
        for r in rows:
            self.assertLessEqual(sum(r['kept_by_camera']),r['points_valid'])
            self.assertLessEqual(r['observed'],r['total'])
        for path in ('reports/archive/13-chain.html','reports/09-base.html'):
            html=Path(path).read_text(encoding='utf8')
            for mark in ('data:image/','data:video/','<video ','<img '):
                self.assertNotIn(mark,html)
            self.assertEqual(html.count('<article class="flowcase"'),59)
