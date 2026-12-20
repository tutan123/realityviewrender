"""Small CPU checks for geometry and the one-step output-layer experiment."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from safetensors.torch import save_file

from rvr.training.fit_endpoint import ResidualFit,pack_output,install_head,check_pairs,SCHEMA,TEACHER
from rvr.geometry.road_view import prepare
from rvr.geometry.side_geometry import side_geometry,project_static
from rvr.geometry.vehicle_handoff import Surface,fill_surface


class PillarTests(unittest.TestCase):
    def test_ground_tree_vehicle_and_scale(self):
        inv=np.maximum(0,np.arange(440,dtype='f')[:,None]-194)*np.ones((1,320),'f')
        inv[100:295,10:120]=105
        labels=np.zeros_like(inv,dtype='uint8')
        labels[180:290,64:80]=1
        depth,road=side_geometry(inv,labels)
        self.assertFalse(road[210,45])
        self.assertTrue(road[335,180])
        self.assertAlmostEqual(depth[200,30],342*1.28/105,places=5)
        self.assertEqual(depth[200,60],0)
        self.assertEqual(depth[200,67],0)
        self.assertEqual(depth[350,260],0)
        d2,r2=side_geometry(inv*4.25,labels)
        np.testing.assert_array_equal(road,r2)
        np.testing.assert_allclose(depth,d2,atol=.0001)

    def test_scale_fallback_and_shape(self):
        z=np.zeros((440,640),'f')
        self.assertEqual(side_geometry(z,z),(None,None))
        self.assertEqual(side_geometry(z+1,z+1),(None,None))
        with self.assertRaises(ValueError):side_geometry(z,z[:100])

    def test_protect_measured_and_moving(self):
        rgb=np.zeros((16,16,3),'f')
        known=np.zeros((16,16),bool)
        moving=known.copy()
        moving[:4]=True
        known[10:]=True
        def scatter(src,d,m,t,k,pix,z,mask,age):
            pix[:]=1
            z[:]=5
        count=project_static(rgb,np.ones_like(known,'f'),None,None,rgb,known,moving,
                             scatter,lambda *args:None)
        self.assertEqual(count,6*16)
        self.assertFalse(rgb[:4].any())
        self.assertFalse(rgb[10:].any())
        self.assertTrue(rgb[4:10].all())

    def test_guards(self):
        for args in (dict(side_depth_fill=True),dict(single_surface=True),dict(wide_history=True)):
            with self.assertRaises(ValueError):prepare(Path('.'),'demo','da3',**args)

    def test_single_surface_protects_unrelated_tracks(self):
        frame=np.ones((18,18,3),'f')
        z=np.ones((18,18),'f')*9
        z[:3,:3]=0
        car=Surface({},0,3,8,0,0,2,frame,z,np.eye(3))
        moving=np.ones(z.shape,bool)
        owner=moving.copy()
        owner[0]=False
        valid=moving.copy()
        reused=np.zeros_like(valid)
        def scatter(src,d,m,t,k,pix,buf,mask,age):
            self.assertAlmostEqual(float(d[-1,-1]),8.25)
            self.assertFalse(m[0,0])
            mask[1:17,1:17]=True
            buf[mask]=8.
            pix[mask]=2.
        fill_surface(car,(0,0),np.eye(4),frame,valid,moving,z,scatter,
                     lambda *args:None,owner,reused,True)
        self.assertTrue(valid[0].all())
        self.assertFalse(valid[-1].any())
        self.assertFalse(reused[0].any())
        self.assertEqual(reused.sum(),256)


class HeadTests(unittest.TestCase):
    def test_unpatchify_inverse(self):
        tokens=torch.arange(2*3*5*7*64).reshape(2,3,5,7,2,2,16)
        z=tokens.permute(0,6,1,2,4,3,5).reshape(2,16,3,10,14)
        torch.testing.assert_close(pack_output(z),tokens.reshape(-1,64))

    def test_cpu_fit_and_accumulation(self):
        rng=torch.Generator().manual_seed(40)
        x=torch.randn((140,8),generator=rng)
        w=torch.randn((8,3),generator=rng)
        y=x@w+2
        stats=ResidualFit(8,3)
        for a,b in zip(x.split(35),y.split(35)):stats.add(a,b)
        dw,db=stats.solve(.000001)
        torch.testing.assert_close(dw,w.T,atol=.00001,rtol=.0001)
        torch.testing.assert_close(db,torch.full((3,),2.))
        with self.assertRaises(ValueError):stats.solve(0)
        with self.assertRaises(ValueError):stats.add(x*float('nan'),y)

    def test_install_only_compatible_head(self):
        net=torch.nn.Module()
        net.head=torch.nn.Module()
        net.head.head=torch.nn.Linear(3,2)
        weights={'weight':torch.ones((2,3)),'bias':torch.zeros(2)}
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'head.safetensors'
            save_file(weights,path)
            with self.assertRaises(ValueError):install_head(net,path)
            save_file(weights,path,metadata=dict(schema=SCHEMA,base=TEACHER,camera='post'))
            install_head(net,path)
            torch.testing.assert_close(net.head.head.weight,weights['weight'])
            with self.assertRaises(ValueError):check_pairs(Path(tmp))


if __name__=='__main__':
    unittest.main()
