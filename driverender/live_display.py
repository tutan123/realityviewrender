"""Bounded, drop-oldest frame delivery for a live New V2 preview."""
from __future__ import annotations

from collections import deque
from threading import Condition, Thread
import time

import numpy as np


class LatestFrameInbox:
    """Small bounded inbox that keeps the newest frame, never back-pressures."""

    def __init__(self, max_items=2):
        if max_items < 1:
            raise ValueError("max_items must be positive")
        self.max_items = max_items
        self._items = deque(maxlen=max_items)
        self._cond = Condition()
        self._next_seq = 0
        self.dropped = 0

    @property
    def latest_seq(self):
        with self._cond:
            return self._next_seq

    def put(self, item):
        with self._cond:
            if len(self._items) == self.max_items:
                self.dropped += 1
            seq = self._next_seq
            self._items.append((seq, item))
            self._next_seq += 1
            self._cond.notify_all()
            return seq

    def wait_next(self, after_seq, timeout=None):
        """Return (seq, item) for a sequence strictly newer than after_seq.

        Returns None on timeout.  Older queued items may be dropped; this is
        intentional for a live display where old frames no longer matter.
        """
        deadline = None if timeout is None else time.perf_counter() + timeout
        with self._cond:
            while self._next_seq - 1 <= after_seq:
                if deadline is None:
                    self._cond.wait()
                else:
                    left = deadline - time.perf_counter()
                    if left <= 0:
                        return None
                    self._cond.wait(left)
            return self._items[-1]


class LiveWindow:
    """Background OpenCV window fed by a LatestFrameInbox.

    The capture thread only calls ``submit`` (non-blocking).  Rendering happens
    in the worker; slow display drops intermediate frames instead of slowing
    generation.  Timestamps are recorded for each actually shown frame.
    """

    def __init__(self, name="DriveRender New V2", *, max_items=2, scale=1.0):
        import cv2
        self.cv2 = cv2
        self.name = name
        self.scale = float(scale)
        self.inbox = LatestFrameInbox(max_items)
        self.shown = []
        self._stop = False
        self._thread = Thread(target=self._run, name="v2-live-window", daemon=True)
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        self._thread.start()

    def submit(self, frame, frame_index=None):
        if self.scale != 1.0:
            frame = self.cv2.resize(frame, None, fx=self.scale, fy=self.scale,
                                    interpolation=self.cv2.INTER_AREA)
        # Keep a stable copy: the decoder may recycle buffers after append.
        return self.inbox.put((np.array(frame, copy=True), frame_index, time.perf_counter()))

    def _run(self):
        last = -1
        while True:
            item = self.inbox.wait_next(last, timeout=0.05)
            if item is None:
                self.cv2.waitKey(1)
                if self._stop:
                    break
                continue
            seq, (frame, frame_index, enqueued) = item
            self.cv2.imshow(self.name, frame)
            self.shown.append(dict(seq=seq, frame=frame_index, enqueued=enqueued,
                                   shown=time.perf_counter()))
            key = self.cv2.waitKey(1) & 0xFF
            last = seq
            if self._stop and seq >= self.inbox.latest_seq - 1:
                break
            if key == 27:
                break
        try:
            self.cv2.destroyWindow(self.name)
        except Exception:
            pass

    def finish(self, *, wait_for_last=True, hold_seconds=0.0):
        """Wait for the newest enqueued frame to be shown, then close."""
        deadline = time.perf_counter() + 10.0
        if wait_for_last:
            target = self.inbox.latest_seq - 1
            while time.perf_counter() < deadline:
                shown = [row["seq"] for row in self.shown]
                if shown and max(shown) >= target:
                    break
                self.cv2.waitKey(1)
                time.sleep(0.01)
        if hold_seconds > 0:
            end = time.perf_counter() + hold_seconds
            while time.perf_counter() < end:
                self.cv2.waitKey(1)
                time.sleep(0.01)
        self._stop = True
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        return dict(shown=len(self.shown), dropped=self.inbox.dropped,
                    shown_times=[row["shown"] for row in self.shown])
