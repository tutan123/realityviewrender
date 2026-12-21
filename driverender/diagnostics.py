"""Device-agnostic phase timing for New V2 diagnostics.

The timer itself only uses a clock and an optional synchronizer callback.  CPU
callers can use it directly (no CUDA); a CUDA caller passes
``torch.cuda.synchronize`` so device work is included.  Tracing is opt-in so
the New V1/default path pays no timing overhead.
"""
from __future__ import annotations

from contextlib import contextmanager
from statistics import median
import time


def cuda_synchronizer(device=None):
    """Return a synchronizer for a CUDA device, or None for CPU/unknown work."""
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a project dependency
        return None
    if device is None:
        return None
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    return lambda: torch.cuda.synchronize(dev)


class PhaseTrace:
    """Collect non-overlapping leaf spans and marks on a shared clock.

    A ``span`` synchronizes before and after taking its timestamps by default;
    ``scope`` only adds fields (for example the window index) to nested spans.
    Parent spans and their children are both kept in the JSON, so callers
    should report a named phase rather than summing every event.
    """

    def __init__(self, *, sync=None, clock=time.perf_counter):
        self.clock = clock
        self.sync = sync
        self._context = []
        if sync is not None:
            sync()
        self.start = clock()
        self.events = []

    def _stamp(self, sync):
        if sync and self.sync is not None:
            self.sync()
        return self.clock() - self.start

    @contextmanager
    def scope(self, **fields):
        self._context.append({k: v for k, v in fields.items() if v is not None})
        try:
            yield self
        finally:
            self._context.pop()

    @contextmanager
    def span(self, name, *, sync=True, **fields):
        start = self._stamp(sync)
        try:
            yield self
        finally:
            end = self._stamp(sync)
            self._add(name, start, end, fields)

    def note(self, name, *, sync=False, **fields):
        """Record an instantaneous milestone (for example the first RGB)."""
        stamp = self._stamp(sync)
        self._add(name, stamp, stamp, fields)
        return stamp

    def record_interval(self, name, start_seconds, end_seconds, **fields):
        """Record a span measured on this same clock outside a ``span`` block.

        Used for the background reader thread, where a device synchronize is
        neither useful nor necessarily safe.
        """
        self._add(name, start_seconds - self.start, end_seconds - self.start, fields)

    def _add(self, name, start, end, fields):
        data = dict(name=name, start=round(start, 6), end=round(end, 6),
                    seconds=round(max(0.0, end - start), 6))
        data.update({k: v for k, v in fields.items() if v is not None})
        for context in self._context:
            for k, v in context.items():
                data.setdefault(k, v)
        self.events.append(data)

    def summary(self):
        grouped = {}
        for event in self.events:
            grouped.setdefault(event["name"], []).append(event["seconds"])
        rows = {}
        for name, values in grouped.items():
            rows[name] = dict(
                count=len(values),
                total_s=round(sum(values), 6),
                min_s=round(min(values), 6),
                median_s=round(median(values), 6),
                max_s=round(max(values), 6),
            )
        return rows

    def to_dict(self):
        return dict(start=0.0, events=self.events, summary=self.summary())

    def write(self, path):
        import json
        from pathlib import Path
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")

