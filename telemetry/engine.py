"""Reconstruction training, paired features, and overlap-averaged scores."""
from contextlib import contextmanager
import gzip
import hashlib
import json
import os
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import SessionWindows
from .io import atomic_json, commit, completed, write_csv

WINDOW = 100
DEFAULTS = dict(seed=2026, epochs=30, patience=8, batch_size=32, threads=1)


def validate_settings(settings):
    if set(settings) != set(DEFAULTS): raise ValueError('Unexpected training settings')
    for k, v in settings.items():
        if type(v) is not int or v < (0 if k == 'seed' else 1) or (k == 'seed' and v >= 2**32):
            raise ValueError(f'Invalid {k}: {v}')


@contextmanager
def isolated_rng(device, seed):
    d = torch.device(device)
    ids = [d.index if d.index is not None else torch.cuda.current_device()] if d.type == 'cuda' else []
    with torch.random.fork_rng(devices=ids):
        torch.manual_seed(seed)
        if ids:
            with torch.cuda.device(ids[0]): torch.cuda.manual_seed(seed)
        yield


def session_seed(seed, sid):
    return (seed + int.from_bytes(hashlib.sha256(sid.encode()).digest()[:4], 'little')) % (2**31)


def _cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _save_torch(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp'); torch.save(value, tmp); os.replace(tmp, path)


def _rng_state(generator):
    ns = np.random.get_state()
    return dict(python_rng=random.getstate(), numpy_rng=(ns[0], ns[1].tolist(), ns[2], ns[3], ns[4]),
                torch_rng=torch.get_rng_state(), loader_rng=generator.get_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def _restore_rng(state, generator):
    random.setstate(state['python_rng']); ns = state['numpy_rng']
    np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
    torch.set_rng_state(state['torch_rng']); generator.set_state(state['loader_rng'])
    if state['cuda_rng'] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all(state['cuda_rng'])


def train(model, inputs, processor, directory, identity, settings, device):
    """Train on nominal sessions. Select the minimum validation MSE checkpoint."""
    directory.mkdir(parents=True, exist_ok=True)
    best_file = directory / "best_model.pth"
    initial_file = directory / "epoch_0000.pth"
    if completed(directory, identity):
        model.load_state_dict(torch.load(best_file, map_location=device, weights_only=True))
        model.eval()
        return json.loads((directory / "summary.json").read_text(encoding="utf-8"))

    def dataset(parts):
        return SessionWindows([(sid, processor.transform(a)) for sid, a in parts], WINDOW)

    tr, va = dataset(inputs.train), dataset(inputs.validation)
    generator = torch.Generator().manual_seed(settings["seed"])
    loader = DataLoader(tr, batch_size=settings["batch_size"], shuffle=True, generator=generator)
    val = DataLoader(va, batch_size=settings["batch_size"], shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history, best_state, best, bad = [], None, float("inf"), 0
    resume = directory / "resume.pth"
    if resume.is_file():
        st = torch.load(resume, map_location="cpu", weights_only=True)
        if st["fingerprint"] != identity or not initial_file.is_file():
            raise ValueError("Inconsistent restart files. Choose a new output root.")
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        history, best_state, best, bad = st["history"], st["best_state"], st["best"], st["bad"]
        _restore_rng(st, generator)
    else:
        _save_torch(initial_file, _cpu_state(model))

    for epoch in range(len(history) + 1, settings["epochs"] + 1):
        if bad >= settings["patience"]:
            break
        tick = time.perf_counter()
        total = vsum = 0.0
        model.train()
        for x, _ in loader:
            x = x.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x)["recon"], x[:, :, :1])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(x)

        model.eval()
        with isolated_rng(device, settings["seed"] + 10007), torch.no_grad():
            for x, _ in val:
                x = x.to(device)
                loss = F.mse_loss(model(x)["recon"], x[:, :, :1])
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite validation loss")
                vsum += float(loss) * len(x)
        value = vsum / len(va)
        if value < best - 1e-12:
            best, bad, best_state = value, 0, _cpu_state(model)
        else:
            bad += 1
        history.append(dict(epoch=epoch, train_loss=total / len(tr), val_loss=value,
                            seconds=time.perf_counter() - tick))
        write_csv(directory / "history.csv", history)
        _save_torch(resume, dict(fingerprint=identity, model=_cpu_state(model),
                    optimizer=optimizer.state_dict(), history=history, best_state=best_state,
                    best=best, bad=bad, **_rng_state(generator)))
        print(f"{directory.parent.name} epoch {epoch}: train={total/len(tr):.7g} val={value:.7g}",
              flush=True)
    if best_state is None:
        raise RuntimeError("No finite validation checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    _save_torch(best_file, best_state)
    summary = dict(parameters=sum(p.numel() for p in model.parameters()),
                   epochs_completed=len(history), best_val_loss=best, train_windows=len(tr),
                   validation_windows=len(va), preprocess=processor.record(), settings=settings,
                   checkpoint_bytes=best_file.stat().st_size)
    atomic_json(directory / "summary.json", summary)
    commit(directory, identity, ["epoch_0000.pth", "best_model.pth", "summary.json", "history.csv"])
    return summary


def score_session(model, raw, processor, device, batch_size, seed, *, paired=None):
    """Average squared errors at each timestamp. Optionally export matched target tokens.

    paired is (initial_model, output_csv_gz, point_labels). The initial model is
    loaded from this run's pre-update state. Labels are only used for export.
    """
    a = processor.transform(raw)
    windows = SessionWindows([("session", a)], WINDOW)
    loader = DataLoader(windows, batch_size=batch_size, shuffle=False)
    accum = np.zeros(len(a), np.float64)
    counts = np.zeros(len(a), np.int64)
    cursor = 0
    model.eval()
    stream = None
    if paired is not None:
        initial, path, labels = paired
        initial.eval()
        window_labels = np.lib.stride_tricks.sliding_window_view(labels, WINDOW).any(axis=1)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        stream = gzip.open(tmp, "wt", encoding="utf-8", newline="")
        fields = [f"{state}{i}" for state in "ba" for i in range(1, 129)]
        stream.write(",".join(["label"] + fields) + "\n")
    try:
        with isolated_rng(device, seed), torch.no_grad():
            for x, _ in loader:
                x = x.to(device)
                out = model(x)
                error = (out["recon"] - x[:, :, :1]).square().squeeze(-1).cpu().numpy()
                if error.shape != (len(x), WINDOW) or not np.isfinite(error).all():
                    raise RuntimeError("Invalid reconstruction error")
                for j, values in enumerate(error, cursor):
                    accum[j:j + WINDOW] += values
                    counts[j:j + WINDOW] += 1
                if stream is not None:
                    before = initial(x)["enc_out"][:, 0, :].cpu().numpy()
                    after = out["enc_out"][:, 0, :].cpu().numpy()
                    rows = np.column_stack((window_labels[cursor:cursor + len(x)], before, after))
                    if rows.shape[1] != 257 or not np.isfinite(rows).all():
                        raise RuntimeError("Expected two finite 128-dimensional target tokens")
                    np.savetxt(stream, rows, delimiter=",", fmt="%.9g")
                cursor += len(x)
    finally:
        if stream is not None:
            stream.close()
    mask = np.arange(len(a)) >= WINDOW
    if not mask.any() or not counts.all():
        raise ValueError("At least 101 rows per scoring session are required")
    if stream is not None:
        os.replace(tmp, path)
    return accum / counts, mask
