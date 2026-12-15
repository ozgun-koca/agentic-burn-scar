"""Non-VLM tools: candidate masks from NBR, region splitting and the measurements given to the VLM."""
import cv2
import numpy as np

from .spectral import nbr, ndvi

MIN_AREA = 64        # pixels; one pixel is 30 m x 30 m, so 64 px is about 5.8 hectares
R_CLOSE = 12         # closing radius in pixels (360 m), chosen on validation among 6, 9 and 12


def close_fill(m, r, max_hole=5000):
    """Morphological closing with a disk of radius r, then fill enclosed holes of up to max_hole pixels."""
    m = m.astype(np.uint8)
    if r > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
    h, w = m.shape
    x, y, bw, bh, area = (st[1:, j] for j in range(5))
    inside = (area <= max_hole) & (x > 0) & (y > 0) & (x + bw < w) & (y + bh < h)
    return m.astype(bool) | np.isin(lab, np.arange(1, n)[inside])


def components(binmask, min_area=MIN_AREA):
    """Connected regions of a mask, largest first; regions under min_area are discarded."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(binmask.astype(np.uint8), connectivity=8)
    comps = [{"id": j, "area": int(st[j, cv2.CC_STAT_AREA]), "bbox": tuple(int(v) for v in st[j, :4])}
             for j in range(1, n) if st[j, cv2.CC_STAT_AREA] >= min_area]
    comps.sort(key=lambda c: -c["area"])
    return lab, comps


def keep_mask(lab, ids):
    return np.isin(lab, list(ids)) if len(ids) else np.zeros(lab.shape, bool)


def filtered(binmask):
    """The mask without regions smaller than MIN_AREA."""
    lab, comps = components(binmask)
    return keep_mask(lab, [c["id"] for c in comps])


class Proposer:
    """Tool 1 (propose): three candidate burn-scar masks, NBR below a strict, medium and loose threshold,
    each repaired with closing and hole filling."""

    def __init__(self, thresholds, r_close=R_CLOSE):
        self.thresholds, self.r_close = thresholds, r_close

    def __call__(self, img):
        n = nbr(img)
        return {name: close_fill(n < t, self.r_close) for name, t in self.thresholds.items()}


def region_stats(img, region, n_map=None, v_map=None):
    """Tool 2 (measure): area and mean NBR / NDVI inside one region."""
    n_map = nbr(img) if n_map is None else n_map
    v_map = ndvi(img) if v_map is None else v_map
    return {"area_pct": round(100 * float(region.mean()), 2),
            "mean_nbr": round(float(n_map[region].mean()), 2), "mean_ndvi": round(float(v_map[region].mean()), 2)}


def ring_stats(img, cands):
    """Area and mean NBR of candidate A and of the rings that B and C add to it (for spectral selection)."""
    n_map = nbr(img)
    rings = {"A": cands["A"], "B minus A": cands["B"] & ~cands["A"], "C minus B": cands["C"] & ~cands["B"]}
    return {k: {"area_pct": round(100 * float(m.mean()), 1), "mean_nbr": round(float(n_map[m].mean()), 2) if m.any() else None}
            for k, m in rings.items()}
