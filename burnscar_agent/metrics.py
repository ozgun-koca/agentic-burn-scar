"""Burn-class IoU / F1 pooled over all pixels of a set of tiles; pixels labelled -1 (missing) are ignored."""
import numpy as np


class Meter:
    def __init__(self):
        self.tp = self.fp = self.fn = 0

    def add(self, pred, mask):
        pred = pred.astype(bool)
        self.tp += int((pred & (mask == 1)).sum())
        self.fp += int((pred & (mask == 0)).sum())
        self.fn += int((~pred & (mask == 1)).sum())
        return self

    @property
    def iou(self): return self.tp / max(self.tp + self.fp + self.fn, 1)

    @property
    def precision(self): return self.tp / max(self.tp + self.fp, 1)

    @property
    def recall(self): return self.tp / max(self.tp + self.fn, 1)

    @property
    def f1(self): return 2 * self.tp / max(2 * self.tp + self.fp + self.fn, 1)

    def row(self):
        return {"IoU": round(self.iou, 4), "F1": round(self.f1, 4), "precision": round(self.precision, 4), "recall": round(self.recall, 4)}


def tile_iou(pred, mask):
    m = Meter().add(pred, mask)
    return 1.0 if m.tp + m.fp + m.fn == 0 else m.iou


def score(preds, tiles, small=None):
    """Pooled metrics, plus IoU on the tiles listed in `small` (indices) if given."""
    m, s = Meter(), Meter()
    for i, (p, (_, mask)) in enumerate(zip(preds, tiles)):
        m.add(p, mask)
        if small is not None and i in small:
            s.add(p, mask)
    row = m.row()
    if small is not None:
        row["IoU small scars"] = round(s.iou, 4)
    return row


def small_scar_tiles(tiles, share=0.05):
    """Indices of tiles whose burned share is above 0 and below `share`."""
    return {i for i, (_, m) in enumerate(tiles) if 0 < (m == 1).mean() < share}


def paired_bootstrap(preds_a, preds_b, tiles, n=2000, seed=0):
    """IoU(a) - IoU(b) with a 95% interval from resampling tiles with replacement."""
    def counts(preds):
        return np.array([[m.tp, m.fp, m.fn] for m in (Meter().add(p, mask) for p, (_, mask) in zip(preds, tiles))], float)
    ca, cb = counts(preds_a), counts(preds_b)
    idx = np.random.default_rng(seed).integers(0, len(tiles), size=(n, len(tiles)))
    iou = lambda c: c[:, 0] / np.maximum(c.sum(1), 1)
    d = iou(ca[idx].sum(1)) - iou(cb[idx].sum(1))
    full = lambda c: c[:, 0].sum() / max(c.sum(), 1)
    return {"difference": float(full(ca) - full(cb)), "ci_low": float(np.percentile(d, 2.5)),
            "ci_high": float(np.percentile(d, 97.5)), "share_above_0": float((d > 0).mean())}
