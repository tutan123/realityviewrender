import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from driverender.models.wan_video_vae import VideoVAE_
from driverender.rollout import generate_windows, window_plan


class Decoder:
    def __init__(self):
        self.calls = []
        self.decoder = None
        self._feat_map = {}
        self.conv2 = lambda x: x

    def _decode(self, decoder, x, memory):
        first = not self.calls
        self.calls.append(x.shape)
        return x.expand(-1, -1, 1 if first else 4, -1, -1)

    decode_chunks = VideoVAE_.decode_chunks
    decode_streaming = VideoVAE_.decode_streaming


class FakePipe:
    device = "cpu"
    torch_dtype = torch.float32
    point_cache = None
    scheduler = SimpleNamespace(timesteps=torch.tensor([1000, 833]))

    def __init__(self):
        self.vae = self
        self.model = Decoder()
        self.dit = SimpleNamespace()
        self.cleared = 0

    def clear_cache(self):
        self.cleared += 1

    def streaming_encode(self, x, include_head):
        return x[:, :, 0 if include_head else 3 :: 4]

    def __call__(self, points, **kw):
        return points

    def streaming_decode_chunks(self, z):
        return self.model.decode_chunks(z, (torch.zeros(3), torch.ones(3)))

    def streaming_decode(self, z):
        return self.model.decode_streaming(z, (torch.zeros(3), torch.ones(3)))


def collect(count, early):
    pipe = FakePipe()
    rows = []

    def source(start, end):
        x = np.minimum(np.arange(start, end), count - 1).astype("uint8")
        frames = np.broadcast_to(x[:, None, None, None], (len(x), 2, 2, 3)).copy()
        return frames, None, None, x, x

    def write(frame):
        rows.append((frame.copy(), len(pipe.model.calls)))

    with patch("driverender.rollout.camera_tokens", return_value=None):
        generate_windows(
            pipe,
            count,
            window_plan(count, pad_last_window=True),
            source,
            None,
            2,
            "euler",
            0,
            SimpleNamespace(append_data=write),
            early_frames=early,
        )
    return rows, pipe.cleared


class DeliveryTests(unittest.TestCase):
    def test_decode_and_padding(self):
        for n in (1, 17, 18, 21, 22, 29, 37, 80):
            with self.subTest(n=n):
                old, _ = collect(n, False)
                new, cleared = collect(n, True)
                self.assertEqual(len(new), n)
                self.assertEqual(cleared, 2)
                np.testing.assert_array_equal([x for x, _ in old], [x for x, _ in new])
                self.assertEqual(new[0][1], 1)
                if n >= 17:
                    self.assertEqual(old[0][1], 5)
                    self.assertEqual(new[1][1], 2)
                if n > 17:
                    self.assertEqual(new[17][1], 6)


class PromptTests(unittest.TestCase):
    @torch.inference_mode()
    def test_staged_matches_direct_forward(self):
        from copy import deepcopy

        from driverender.models.wan_video_text_encoder import WanTextEncoder
        from prepare_v1 import encode_staged

        tiny = WanTextEncoder(
            vocab=32, dim=64, dim_attn=64, dim_ffn=128, num_heads=4, num_layers=3
        )
        tiny = tiny.eval().bfloat16()
        ids = torch.arange(10)[None]
        mask = (ids < 7).long()
        expected = tiny(ids, mask).masked_fill(mask[:, :, None] == 0, 0)
        staged = deepcopy(tiny)
        actual = encode_staged(staged, ids, mask, "cpu")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(all(p.is_meta for p in staged.blocks.parameters()))
