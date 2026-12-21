"""Causal rank and quantile rules. Reset test history across support gaps."""
from bisect import bisect_left, bisect_right, insort
from collections import deque
from math import ceil

import numpy as np


HISTORY_RULES = ("rolling_q995_w1000", "lagcum_q995_l100",
                 "ucp005_w5000", "floor_ucp005_w5000", "ucp01_w5000")


class _RollingHistory:
    def __init__(self, values, window):
        self.window = window
        self.queue = deque(values[-window:])
        self.ordered = sorted(self.queue)

    def append(self, value):
        if len(self.queue) == self.window:
            old = self.queue.popleft()
            self.ordered.pop(bisect_left(self.ordered, old))
        insort(self.ordered, value)
        self.queue.append(value)


def _q995(ordered, numpy_lerp):
    # The MSL rolling source uses weighted addition; lagged cumulative used
    # numpy.percentile(linear). Match both forms at floating-point boundaries.
    pos = .995 * (len(ordered) - 1)
    lo, hi = int(pos), ceil(pos)
    if lo == hi:
        return ordered[lo]
    a, b = ordered[lo], ordered[hi]
    w = pos - lo
    if not numpy_lerp:
        return (1 - w) * a + w * b
    return b - (b - a) * (1 - w) if w >= .5 else a + (b - a) * w


def history_predict(scores, indices, calibration_records):
    """Return five boolean predictions aligned with the eligible score indices."""
    arrays = [np.asarray(s, dtype=np.float64) for _, s in calibration_records]
    if not arrays or any(a.ndim != 1 or not a.size or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Each nominal calibration record must have finite 1D scores")
    values = np.asarray(scores, dtype=np.float64)
    ix = np.asarray(indices)
    if (values.ndim != 1 or not values.size or ix.shape != values.shape or
            not np.isfinite(values).all() or not np.issubdtype(ix.dtype, np.integer)
            or np.any(np.diff(ix) <= 0)):
        raise ValueError("Expected finite 1D scores aligned to increasing integer indices")
    normal = np.concatenate(arrays)
    floor = float(np.percentile(normal, 99.5))
    normal = normal.tolist()
    out = {name: np.zeros(len(ix), dtype=bool) for name in HISTORY_RULES}
    rolling, lagged, rank, floored, rank01 = (out[k] for k in HISTORY_RULES)
    edges = np.r_[0, np.flatnonzero(np.diff(ix) != 1) + 1, len(ix)]
    for start, stop in zip(edges[:-1], edges[1:]):
        recent = _RollingHistory(normal, 1000)
        ranks = _RollingHistory(normal, 5000)
        mature = sorted(normal)
        for t in range(start, stop):
            x = float(values[t])
            if t - start > 100:
                insort(mature, float(values[t-101]))
            rolling[t] = x >= _q995(recent.ordered, False)
            lagged[t] = x >= _q995(mature, True)
            n = len(ranks.ordered)
            # Original legacy rank, including the zero numerator for a tied maximum.
            upper_tail = (n - bisect_right(ranks.ordered, x)) / (n + 1)
            rank01[t] = upper_tail < .01
            rank[t] = upper_tail < .005
            floored[t] = rank[t] and x >= floor
            recent.append(x)
            ranks.append(x)
    return out
