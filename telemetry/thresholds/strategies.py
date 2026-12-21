"""Only scores are passed to the threshold functions. Never fit on labels."""
from __future__ import annotations
import numpy as np
from .history_rules import history_predict, _RollingHistory, _q995
from .rules import segments

DEFAULT_Q = (.98, .99, .995, .999)


def qname(q):
    return format(q, ".15g").replace(".", "p")


def quantiles(text):
    q = tuple(float(v) for v in text.split(","))
    if not q or any(not 0 <= v <= 1 for v in q) or len(set(map(qname, q))) != len(q):
        raise ValueError("--q must contain distinct, representable probabilities in [0,1]")
    return q


def historical_only(values, indices):
    """Calibration-free online threshold, first sample has no prior observations."""
    out = np.zeros(len(values), bool)
    for sl in segments(indices):
        past = _RollingHistory([], 1000)
        for i in range(sl.start, sl.stop):
            x = float(values[i])
            if past.ordered:
                out[i] = x >= _q995(past.ordered, True)
            past.append(x)
    return out


def shift(values, indices, center, window):
    delta = np.zeros(len(values))
    for sl in segments(indices):
        x = values[sl]
        if len(x) <= window:
            continue
        w = np.lib.stride_tricks.sliding_window_view(x[:-1], window)
        batch = max(1, 400000 // window)
        for start in range(0, len(w), batch):
            med = np.median(w[start:start+batch], axis=1)
            offset = sl.start + window + start
            delta[offset:offset+len(med)] = med - center
    return delta


class Strategies:
    def __init__(self, calibration, native, qs=DEFAULT_Q, window=100):
        self.qs, self.window = qs, window
        if window < 1:
            raise ValueError("Invalid history length")
        self.calibration = [(sid, np.asarray(a, dtype=float)) for sid, a in calibration]
        self.native = native
        if native is not None and not np.isfinite(native):
            raise ValueError("Invalid original cutoff")
        self.normal = np.asarray([], float)
        self.cut = {}
        if self.calibration:
            if any(v.ndim != 1 or not v.size or not np.isfinite(v).all() for _, v in self.calibration):
                raise ValueError("Invalid normal scores")
            self.normal = np.concatenate([v for _, v in self.calibration])
            self.cut = dict(zip(qs, map(float, np.quantile(self.normal, qs))))
            self.median = float(np.median(self.normal))

    def predict(self, scores, indices):
        x = np.asarray(scores, dtype=float)
        ix = np.asarray(indices)
        if (not x.size or x.ndim != 1 or not np.isfinite(x).all() or x.shape != ix.shape or
                not np.issubdtype(ix.dtype, np.integer) or (ix[1:] <= ix[:-1]).any()):
            raise ValueError("Invalid scores or indices")
        pred = {}
        fixed = {}
        if self.native is not None:
            fixed["native"] = self.native
        for q, t in zip(self.qs, np.quantile(x, self.qs)):
            fixed["offline_"+qname(q)] = float(t)
        pred["past_only_q995_w1000"] = historical_only(x, ix)
        if self.cut:
            delta = shift(x, ix, self.median, self.window)
            for q, t in self.cut.items():
                suffix = qname(q)
                fixed["normal_"+suffix] = t
                # Two-sided drift correction, no lower bound or persistence filter.
                pred["shift_"+suffix] = x >= t + delta
                # Historical one-sided variant is reported separately.
                pred["rise_"+suffix] = x >= t + np.maximum(0., delta)
            pred.update(history_predict(x, ix, self.calibration))
        pred.update({k: x >= v for k, v in fixed.items()})
        return pred, fixed
