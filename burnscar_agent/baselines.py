"""Comparison systems: the required single-pass VLM baseline, the tool alone, and label-using ceilings."""
import numpy as np

from . import prompts
from .metrics import tile_iou
from .tools import Proposer, components, filtered, keep_mask
from .views import GRID, cells_to_mask, grid_view


def single_pass(vlm, stats, img, mask=None):
    """Required baseline: one VLM call on the tile with a 16 x 16 grid; the VLM lists the burned cells."""
    ans = vlm(prompts.single_pass_prompt(GRID), [grid_view(stats.false_colour(img))], tag="single_pass")
    return cells_to_mask(ans.get("burned_cells", []), shape=img.shape[:2])


def tool_only(proposer, img, mask=None):
    """The proposal tool alone: repaired candidate B, small regions removed. No VLM."""
    return filtered(proposer(img)["B"])


def oracle_keep(cand, mask, k=None):
    """Keeps the regions that are at least half burned (uses labels); regions beyond the k largest stay as proposed."""
    lab, comps = components(cand)
    keep = []
    for rank, c in enumerate(comps):
        valid = (lab == c["id"]) & (mask >= 0)
        if (k is not None and rank >= k) or valid.sum() == 0 or (mask[valid] == 1).mean() >= 0.5:
            keep.append(c["id"])
    return keep_mask(lab, keep), len(comps)


def oracle_best(cands, mask, k=8):
    """Ceiling of the agent's design: perfect selection and perfect review of the k largest regions."""
    results = [oracle_keep(c, mask, k) for c in cands]
    return max(results, key=lambda r: tile_iou(r[0], mask))
