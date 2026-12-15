"""The agent: propose -> select -> review (with zoom and spectral re-check) -> stop.

The agent never sees the labels. Every step is written to a trace so a run can be inspected and replayed.
"""
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from . import prompts
from .spectral import nbr, ndvi
from .tools import Proposer, components, keep_mask, region_stats, ring_stats
from .views import outline_view, select_view, zoom_view

ORDER = "ABC"


@dataclass(frozen=True)
class AgentConfig:
    max_calls: int = 12               # stop rule: at most this many VLM calls per tile
    top_k: int = 8                    # review the k largest regions; smaller ones stay as proposed
    selection: str = "single"         # "single", "vote" (median of 3 answers) or "spectral" (ring NBR in the prompt)
    votes: int = 3
    allow_zoom: bool = True           # ablation switch: zoom tool
    use_stats: bool = True            # ablation switch: measured NBR / NDVI in the review prompt
    do_review: bool = True            # ablation switch: review step
    verify: bool = True               # spectral re-check of drops
    fixed_choice: Optional[str] = None  # ablation: use this candidate instead of asking the VLM


def ordinal_median(choices):
    """Median on the strict-to-loose order A < B < C; three different answers give B."""
    return sorted(choices, key=ORDER.index)[len(choices) // 2]


class BurnScarAgent:
    def __init__(self, vlm, stats, config=AgentConfig(), r_close=12):
        self.vlm, self.stats, self.cfg = vlm, stats, config
        self.propose = Proposer(stats.thresholds, r_close)
        self.nbr_conflict = stats.ref["nbr_burn"][1]   # a drop is challenged at or below the median burn-scar NBR

    def with_config(self, **changes):
        return BurnScarAgent(self.vlm, self.stats, replace(self.cfg, **changes), self.propose.r_close)

    # ---- step 2: select -------------------------------------------------------------------------
    def select(self, img, cands, fc):
        """Returns (choice, trace entry, number of VLM calls)."""
        cfg = self.cfg
        areas = {k: round(100 * float(v.mean()), 1) for k, v in cands.items()}
        if cfg.fixed_choice:
            return cfg.fixed_choice, {"step": "select", "choice": cfg.fixed_choice, "areas": areas,
                                      "reason": "fixed (ablation)", "fixed": True}, 0
        view = select_view(fc, cands)
        if cfg.selection == "single":
            ans = self.vlm(prompts.select_prompt(areas), [view], tag="select")
            choice = ans.get("choice") if ans.get("choice") in cands else "B"
            return choice, {"step": "select", "choice": choice, "areas": areas, "reason": ans.get("reason", "")}, 1
        if cfg.selection == "vote":
            base, picks = prompts.select_prompt(areas), []
            for k in range(cfg.votes):
                ans = self.vlm(base if k == 0 else base + f"\n(Independent attempt {k + 1}.)", [view], tag="select_vote")
                picks.append(ans.get("choice") if ans.get("choice") in cands else "B")
            choice = ordinal_median(picks)
            return choice, {"step": "select", "choice": choice, "areas": areas, "votes": picks,
                            "reason": f"median of {cfg.votes} answers {picks}"}, cfg.votes
        if cfg.selection == "spectral":
            ans = self.vlm(prompts.spectral_select_prompt(areas, ring_stats(img, cands), self.stats.ref), [view], tag="select_spectral")
            choice = ans.get("choice") if ans.get("choice") in cands else "B"
            return choice, {"step": "select", "choice": choice, "areas": areas, "reason": ans.get("reason", "")}, 1
        raise ValueError(cfg.selection)

    # ---- the loop -------------------------------------------------------------------------------
    def run(self, img, mask=None):
        """Returns (final mask, trace). `mask` is accepted for a uniform interface and never used."""
        cfg, ref = self.cfg, self.stats.ref
        fc = self.stats.false_colour(img)
        n_map, v_map = nbr(img), ndvi(img)
        cands = self.propose(img)                                             # 1. propose (tool)
        choice, entry, select_calls = self.select(img, cands, fc)             # 2. select (VLM)
        trace = [entry]
        # The selection calls of the voting / spectral variants are counted at the end, as in the experiments.
        calls = select_calls if cfg.selection == "single" else 0

        lab, comps = components(cands[choice])
        kept = {c["id"] for c in comps}
        stop = "review skipped (ablation)"
        if cfg.do_review:
            stop = "all reviewed regions decided"
            for c in comps[:cfg.top_k]:                                       # 3. review (VLM)
                if calls >= cfg.max_calls:
                    stop = "call budget spent"
                    break
                region = lab == c["id"]
                stats = region_stats(img, region, n_map, v_map)
                ans = self.vlm(prompts.review_prompt(stats, cfg.allow_zoom, cfg.use_stats, ref), [outline_view(fc, region)], tag="review")
                calls += 1
                zoomed = False
                if cfg.allow_zoom and ans.get("decision") == "zoom" and calls < cfg.max_calls:   # tool call: zoom
                    ans = self.vlm(prompts.review_prompt(stats, False, cfg.use_stats, ref),
                                   [zoom_view(fc, n_map, region, c["bbox"])], tag="review_zoom")
                    calls += 1
                    zoomed = True
                decision = "drop" if ans.get("decision") == "drop" else "keep"
                first, rechecked = decision, False
                if cfg.verify and decision == "drop" and stats["mean_nbr"] <= self.nbr_conflict and calls < cfg.max_calls:
                    # 4. verify (tool): the spectral check disagrees with the drop, so the VLM looks again
                    view = zoom_view(fc, n_map, region, c["bbox"]) if cfg.allow_zoom else outline_view(fc, region)
                    ans = self.vlm(prompts.recheck_prompt(stats, ans.get("reason", ""), cfg.allow_zoom, ref), [view], tag="recheck")
                    calls += 1
                    decision = "drop" if ans.get("decision") == "drop" else "keep"
                    rechecked = True
                if decision == "drop":
                    kept.discard(c["id"])
                trace.append({"step": "review", "region": c["id"], "bbox": c["bbox"], **stats, "zoomed": zoomed,
                              "first decision": first, "rechecked": rechecked, "decision": decision, "reason": ans.get("reason", "")})
        trace.append({"step": "stop", "why": stop})                           # 5. stop
        if cfg.selection != "single" and not cfg.fixed_choice:
            calls += select_calls
        trace.append({"step": "summary", "vlm_calls": calls, "regions": len(comps), "kept": len(kept), "choice": choice})
        return keep_mask(lab, kept), trace
