"""Point and point-adjusted evaluation on the original support; gaps break events."""
import numpy as np


def segments(indices):
    """Slices of consecutive eligible timestamps; elapsed time is measured in samples."""
    cuts = np.flatnonzero(np.diff(indices) != 1) + 1
    for left, right in zip(np.r_[0, cuts], np.r_[cuts, len(indices)]):
        yield slice(left, right)


def runs(a):
    edges = np.flatnonzero(np.diff(np.r_[False, a, False].astype(np.int8)))
    return zip(edges[::2], edges[1::2])


def evaluate(labels, pred, indices):
    """Return point and point-adjusted metrics plus one record per true event."""
    y, pred, indices = map(np.asarray, (labels, pred, indices))
    if (y.ndim != 1 or not len(y) or y.shape != pred.shape or y.shape != indices.shape
            or not np.issubdtype(indices.dtype, np.integer) or (indices[1:] <= indices[:-1]).any()
            or not np.isin(y, [0, 1]).all() or not np.isin(pred, [0, 1]).all()):
        raise ValueError("Expected aligned binary arrays and increasing integer indices")
    y, pred = y.astype(bool), pred.astype(bool)
    adjusted = pred.copy()
    events = []
    fp_mask = ~y & pred
    false_runs = 0
    for sl in segments(indices):
        false_runs += sum(1 for _ in runs(fp_mask[sl]))
        for a, b in runs(y[sl]):
            a, b = a + sl.start, b + sl.start
            hits = np.flatnonzero(pred[a:b])
            if len(hits):
                adjusted[a:b] = True
            events.append(dict(start=int(indices[a]), end=int(indices[b-1]), length=int(b-a),
                               hit=int(bool(len(hits))), delay=int(hits[0]) if len(hits) else None))
    row = {"n": len(y), "normal": int((~y).sum()), "positives": int(y.sum()),
           "fp": int(fp_mask.sum()), "false_runs": false_runs, "events": len(events),
           "hit": sum(e["hit"] for e in events)}
    for name, decision in (("raw", pred), ("pa", adjusted)):
        tp = int((decision & y).sum())
        fp = row["fp"]
        fn = int(y.sum()) - tp
        row.update({
            name + "_tp": tp,
            name + "_fn": fn,
            name + "_tn": row["normal"] - fp,
            name + "_p": tp / max(1, tp + fp),
            name + "_r": tp / max(1, tp + fn),
            name + "_f1": 2 * tp / max(1, 2 * tp + fp + fn),
        })
    row["fpr"] = row["fp"] / row["normal"] if row["normal"] else None
    return row, events
