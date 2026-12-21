"""Fit channel statistics on training samples and create within-record windows."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class Preprocessor:
    """Fit once per entity on the list of (session_id, [time, channel]) pairs."""

    def __init__(self, kind: str, arrays: list):
        self.kind = kind
        a = np.concatenate([x for _, x in arrays]).astype(np.float64)
        if a.ndim != 2 or not a.size or not np.isfinite(a).all():
            raise ValueError("Training arrays must be finite, nonempty [time, channel] matrices")
        if kind == "raw":
            self.center, self.scale = np.zeros(a.shape[1]), np.ones(a.shape[1])
        elif kind == "standard":
            self.center, self.scale = a.mean(0), a.std(0)
        elif kind == "minmax":
            self.center, self.scale = a.min(0), np.ptp(a, axis=0)
        else:
            raise ValueError(f"Unknown preprocessing {kind}")
        self.scale = np.where(self.scale > 1e-12, self.scale, 1.0)

    def transform(self, a: np.ndarray) -> np.ndarray:
        if a.ndim != 2 or a.shape[1] != len(self.center):
            raise ValueError("Expected [time, fitted_channels]")
        b = ((a.astype(np.float64) - self.center) / self.scale).astype(np.float32)
        if not np.isfinite(b).all():
            raise ValueError("Nonfinite transformed input")
        return b

    def record(self) -> dict:
        return dict(kind=self.kind, center=self.center.tolist(), scale=self.scale.tolist(),
                    fit="training observations only")


class AttitudePreprocessor(Preprocessor):
    """Apply z-scoring, then a causal EMA. Call transform once per full record."""

    def __init__(self, arrays: list, alpha: float = 0.8, normalization: str = "standard"):
        if not np.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("EMA alpha must be in (0,1]")
        if normalization not in ("standard", "raw"):
            raise ValueError("Use standard or raw normalization")
        super().__init__(normalization, arrays)
        self.alpha = float(alpha)

    def transform(self, a: np.ndarray) -> np.ndarray:
        z = super().transform(a)
        if len(z) == 0 or self.alpha == 1:
            return z
        out = np.empty_like(z)
        state = z[0].astype(np.float64)
        out[0] = state
        for i in range(1, len(z)):
            state = self.alpha * z[i].astype(np.float64) + (1 - self.alpha) * state
            out[i] = state
        return out

    def record(self) -> dict:
        return dict(**super().record(), denoise="causal EMA", alpha=self.alpha,
                    order="train-fitted scaling then EMA", initial_state="first sample of each session",
                    time_base="sample index", clip=False, labels="unchanged original injection intervals")


class SessionWindows(Dataset):
    """Enumerate stride-one windows without crossing a session boundary.

    For reconstruction (horizon=0), the second returned tensor is a placeholder.
    In prediction mode, incomplete future targets are right-padded with zeros.
    """

    def __init__(self, arrays: list, window: int, horizon: int = 0, prediction=False):
        if window <= 0 or horizon < 0:
            raise ValueError("Window must be positive and horizon nonnegative")
        self.arrays, self.window = arrays, window
        self.horizon, self.prediction = horizon, prediction
        required_future = 1 if prediction and horizon else horizon
        self.counts = [max(0, len(a) - window - required_future + 1) for _, a in arrays]
        self.ends = np.cumsum(self.counts)
        if not sum(self.counts):
            raise ValueError("No legal within-session windows for this model")

    def __len__(self):
        return int(self.ends[-1])

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        si = int(np.searchsorted(self.ends, index, side="right"))
        start = int(index - (self.ends[si - 1] if si else 0))
        return si, start

    def __getitem__(self, index):
        si, start = self.locate(index)
        a = self.arrays[si][1]
        end = start + self.window
        x = torch.from_numpy(np.array(a[start:end], copy=True))
        y = np.zeros((max(self.horizon, 1), 1), dtype=np.float32)
        if self.horizon:
            n = min(self.horizon, len(a) - end)
            y[:n, 0] = a[end:end + n, 0]
        return x, torch.from_numpy(y)
