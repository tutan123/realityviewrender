"""Small CPU tests for held-out view evaluation and Japanese scan decoding."""
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from rvr.evaluation.cross_eval import score,align_wide
from rvr.data.pcd_xyz import load_xyz,decompress_lzf


class CrossTests(unittest.TestCase):
    def test_identity_alignment_needs_no_reference_pixels(self):
        eye=np.stack([np.eye(4)]*2)
        rgb=np.arange(2*6*8*3,dtype=np.uint8).reshape(2,6,8,3)
        scene=dict(rgb=rgb,K=np.eye(3),target_K=np.eye(3),c2w=eye,target_c2w=eye)
        np.testing.assert_array_equal(align_wide(scene),rgb)

    def test_lzf_overlapping_reference(self):
        stream=np.frombuffer(bytes([1,65,66,128,1]),np.uint8)
        self.assertEqual(decompress_lzf(stream,8).tobytes(),b'ABABABAB')
        for size in (4,9):
            with self.assertRaises(ValueError):decompress_lzf(stream,size)
        with self.assertRaises(ValueError):decompress_lzf(np.array([32,0],np.uint8),3)

    def test_compressed_versus_uncompressed(self):
        xyz=np.array([[1,2,3],[4,5,6]],'<f4')
        header=b'FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nPOINTS 2\nDATA '
        with TemporaryDirectory() as folder:
            f=Path(folder)/'test.pcd'
            f.write_bytes(header+b'binary\n'+xyz.tobytes())
            np.testing.assert_array_equal(load_xyz(f),xyz)
            payload=bytes([23])+xyz.T.tobytes()
            f.write_bytes(header+b'binary_compressed\n'+struct.pack('<II',len(payload),24)+payload)
            np.testing.assert_array_equal(load_xyz(f),xyz)
            f.write_bytes(f.read_bytes()[:-1])
            with self.assertRaises(ValueError):load_xyz(f)

    def test_score_matches_boundary(self):
        a=np.zeros((37,6,8,3),np.uint8)
        b=a.copy()
        b[17:]=20
        r=score(a,b)
        self.assertAlmostEqual(r['mae'],20*20/37,places=5)
        self.assertAlmostEqual(r['boundary'],20)
        self.assertAlmostEqual(r['delta'],20/36,places=5)
        self.assertEqual(score(b,b)['mae'],0.)
