import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from driverender.diagnostics import PhaseTrace
from driverender.live_display import LatestFrameInbox
from driverender.rollout import generate_windows, window_plan


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class TraceTests(unittest.TestCase):
    def test_cpu_trace_without_cuda(self):
        clock = FakeClock()
        syncs = []
        trace = PhaseTrace(clock=clock, sync=lambda: syncs.append(clock.t))
        with trace.span("input"):
            clock.t += 2.0
        with trace.scope(window=1):
            with trace.span("step", step=0):
                clock.t += 3.0
        trace.note("first")
        self.assertEqual(trace.events[0], dict(
            name="input", start=0.0, end=2.0, seconds=2.0))
        self.assertEqual(trace.events[1]["window"], 1)
        self.assertEqual(trace.events[1]["step"], 0)
        self.assertEqual(trace.events[1]["seconds"], 3.0)
        self.assertEqual(trace.events[2]["seconds"], 0.0)
        # init, then before/after each synchronized span; notes do not sync.
        self.assertEqual(len(syncs), 5)
        self.assertEqual(trace.summary()["step"]["count"], 1)

    def test_json_dict(self):
        trace = PhaseTrace(clock=FakeClock())
        trace.note("first", frame=0)
        record = trace.to_dict()
        self.assertEqual(record["summary"]["first"]["count"], 1)
        self.assertEqual(record["events"][0]["frame"], 0)


class FakeDecoder:
    def __init__(self):
        self.calls = []
        self._feat_map = {}
        self.conv2 = lambda x: x

    def _decode(self, decoder, x, memory):
        first = not self.calls
        self.calls.append(x.shape)
        return x.expand(-1, -1, 1 if first else 4, -1, -1)


class FakePipe:
    device = "cpu"
    torch_dtype = torch.float32
    point_cache = None
    scheduler = SimpleNamespace(timesteps=torch.tensor([1000, 833]))

    def __init__(self):
        self.vae = self
        self.model = FakeDecoder()
        self.model.decoder = object()
        self.dit = SimpleNamespace()
        self.cleared = 0

    def clear_cache(self):
        self.cleared += 1

    def streaming_encode(self, x, include_head):
        return x[:, :, 0 if include_head else 3 :: 4]

    def __call__(self, points, *, trace=None, **kw):
        if trace is not None:
            with trace.span("denoise"):
                for step in range(kw["steps"]):
                    with trace.span("denoise_step", step=step):
                        pass
        return points

    def streaming_decode_chunks(self, z):
        from driverender.models.wan_video_vae import VideoVAE_
        return VideoVAE_.decode_chunks(self.model, z, (torch.zeros(3), torch.ones(3)))

    def streaming_decode(self, z):
        from driverender.models.wan_video_vae import VideoVAE_
        return VideoVAE_.decode_streaming(self.model, z, (torch.zeros(3), torch.ones(3)))


def collect(with_trace):
    pipe = FakePipe()
    writer_rows = []
    rows = []

    def source(start, end):
        x = np.minimum(np.arange(start, end), 36).astype("uint8")
        frames = np.broadcast_to(x[:, None, None, None], (len(x), 2, 2, 3)).copy()
        return frames, None, None, x, x

    def write(frame):
        writer_rows.append(frame.copy())

    trace = PhaseTrace(clock=FakeClock()) if with_trace else None
    with patch("driverender.rollout.camera_tokens", return_value=None):
        generate_windows(
            pipe, 37, window_plan(37, pad_last_window=True), source,
            None, 2, "euler", 0, SimpleNamespace(append_data=write),
            early_frames=True, trace=trace,
        )
    events = list(trace.events) if trace is not None else []
    return np.stack(writer_rows), events, pipe.cleared


class WindowTraceTests(unittest.TestCase):
    def test_trace_is_opt_in_and_does_not_change_frames(self):
        plain, _, cleared_plain = collect(False)
        traced, events, cleared_traced = collect(True)
        names = [e["name"] for e in events]
        np.testing.assert_array_equal(plain, traced)
        self.assertEqual(cleared_plain, cleared_traced)
        for name in ("window_read", "window_wait", "points_encode",
                     "camera_tokens", "denoise", "denoise_step",
                     "vae_decode_emit", "rollout_end"):
            self.assertIn(name, names)
        steps = [e for e in events if e["name"] == "denoise_step"]
        self.assertEqual(len(steps), 4)
        self.assertEqual({e["window"] for e in steps}, {0, 1})
        self.assertEqual({e["step"] for e in steps}, {0, 1})

class InboxTests(unittest.TestCase):
    def test_drop_oldest_and_latest_wait(self):
        inbox = LatestFrameInbox(max_items=2)
        for value in ("a", "b", "c"):
            inbox.put(value)
        self.assertEqual(inbox.dropped, 1)
        self.assertEqual(inbox.wait_next(0, timeout=0.01), (2, "c"))
        self.assertIsNone(inbox.wait_next(2, timeout=0.01))


if __name__ == "__main__":
    unittest.main()
