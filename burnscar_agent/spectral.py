"""Spectral indices, training-set statistics and the false-colour composite the VLM looks at.

Everything the agent needs from the training set (NBR thresholds, reference values, display stretch)
comes from per-pixel histograms over the 459 training tiles. No model is trained.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

EDGES = np.linspace(-1, 1, 401)          # index histograms: 400 bins of width 0.005
REFL_EDGES = np.linspace(0, 1, 1001)     # reflectance histograms per band
DELTA = 0.10                             # spacing of the strict / medium / loose NBR thresholds


def _nd(a, b):
    out = (a - b) / (a + b + 1e-6)
    return np.clip(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0).astype(np.float32)


def nbr(img):
    """Normalized Burn Ratio (NIR - SWIR2) / (NIR + SWIR2) with a 5x5 median filter. Low values suggest burning."""
    return cv2.medianBlur(_nd(img[..., 3], img[..., 5]), 5)


def ndvi(img):
    """Normalized Difference Vegetation Index (NIR - Red) / (NIR + Red)."""
    return _nd(img[..., 3], img[..., 2])


def scan_train(tiles):
    """Histograms of NBR and NDVI for burned / unburned pixels and of each band's reflectance."""
    H = {k: np.zeros(400, np.int64) for k in ("nbr_burn", "nbr_other", "ndvi_burn", "ndvi_other")}
    band_hist = np.zeros((6, 1000), np.int64)
    for img, mask in tiles:
        burn, other = mask == 1, mask == 0
        for name, index in (("nbr", nbr(img)), ("ndvi", ndvi(img))):
            H[name + "_burn"] += np.histogram(index[burn], bins=EDGES)[0]
            H[name + "_other"] += np.histogram(index[other], bins=EDGES)[0]
        for b in range(6):
            band_hist[b] += np.histogram(np.clip(img[..., b][mask >= 0], 0, 1), bins=REFL_EDGES)[0]
    return dict(H, band_hist=band_hist)


def quantile(hist, edges, q):
    c = np.cumsum(hist) / hist.sum()
    return float(edges[1:][min(np.searchsorted(c, q), len(hist) - 1)])


@dataclass
class TrainStats:
    """Values derived from the training histograms."""
    thresholds: dict      # NBR thresholds for candidates A (strict), B (medium), C (loose)
    t_best: float         # NBR threshold with the best training IoU
    train_iou: float      # that IoU
    ref: dict             # [25th percentile, median, 75th percentile] of NBR / NDVI for burned and unburned pixels
    lo: list              # per-band 2nd percentile of reflectance (display stretch)
    hi: list              # per-band 98th percentile

    @classmethod
    def from_histograms(cls, S):
        tp = np.cumsum(S["nbr_burn"]); fp = np.cumsum(S["nbr_other"]); fn = S["nbr_burn"].sum() - tp
        iou_curve = tp / np.maximum(tp + fp + fn, 1)
        t_best = float(EDGES[1:][iou_curve.argmax()])
        thresholds = {"A": round(t_best - DELTA, 3), "B": round(t_best, 3), "C": round(t_best + DELTA, 3)}
        ref = {k: [round(quantile(S[k], EDGES, q), 2) for q in (0.25, 0.5, 0.75)]
               for k in ("nbr_burn", "nbr_other", "ndvi_burn", "ndvi_other")}
        lo = [quantile(S["band_hist"][b], REFL_EDGES, 0.02) for b in range(6)]
        hi = [quantile(S["band_hist"][b], REFL_EDGES, 0.98) for b in range(6)]
        return cls(thresholds, t_best, float(iou_curve.max()), ref, lo, hi)

    @classmethod
    def load_or_scan(cls, path, train_tiles_fn):
        """Reads the histograms from `path` (.npz) or scans the training tiles once and saves them."""
        path = Path(path)
        if path.exists():
            S = dict(np.load(path))
        else:
            S = scan_train(train_tiles_fn())
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **S)
        return cls.from_histograms(S)

    def composite(self, img, bands):
        out = np.stack([np.clip((img[..., b] - self.lo[b]) / (self.hi[b] - self.lo[b] + 1e-6), 0, 1) for b in bands], -1)
        return (out * 255).astype(np.uint8)

    def false_colour(self, img):
        """SWIR2, NIR, Red: burn scars look dark red or maroon, vegetation green, water black."""
        return self.composite(img, (5, 3, 2))

    def true_colour(self, img):
        return self.composite(img, (2, 1, 0))
