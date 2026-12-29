"""Offline tests: synthetic tiles and a scripted VLM, no network and no API key needed.

    pip install -r requirements.txt pytest
    pytest -q
"""
import json

import numpy as np
import pytest

from burnscar_agent import (AgentConfig, BudgetExceeded, BurnScarAgent, CacheMiss, Meter, Proposer, TrainStats, VLM,
                            cache_only_backend, tile_iou)
from burnscar_agent.baselines import oracle_best, oracle_keep
from burnscar_agent.spectral import scan_train
from burnscar_agent.views import cells_to_mask


def synthetic_tile(seed, scars=((150, 200, 60), (380, 120, 25))):
    """Vegetation background with round burn scars: low NIR and high SWIR2 inside the scars."""
    rng = np.random.default_rng(seed)
    img = np.empty((512, 512, 6), np.float32)
    img[..., :] = [0.04, 0.07, 0.05, 0.35, 0.20, 0.10]
    img += rng.normal(0, 0.01, img.shape).astype(np.float32)
    yy, xx = np.mgrid[:512, :512]
    mask = np.zeros((512, 512), np.int16)
    for cy, cx, r in scars:
        inside = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
        img[inside] = [0.05, 0.06, 0.08, 0.15, 0.25, 0.30]
        mask[inside] = 1
    return np.clip(img, 0, 1), mask


@pytest.fixture(scope="module")
def stats():
    return TrainStats.from_histograms(scan_train([synthetic_tile(s) for s in range(4)]))


class ScriptedBackend:
    """Picks candidate B, asks to zoom on the first look, then keeps everything. Counts the calls."""
    def __init__(self, decision="keep"):
        self.calls, self.decision = 0, decision

    def __call__(self, prompt, pngs, want_json):
        self.calls += 1
        assert all(p[:8] == b"\x89PNG\r\n\x1a\n" for p in pngs)
        if '"choice"' in prompt:
            return json.dumps({"choice": "B", "reason": "test"}), 100, 10
        if '"zoom"' in prompt:
            return json.dumps({"decision": "zoom", "reason": "test"}), 100, 10
        return json.dumps({"decision": self.decision, "reason": "test"}), 100, 10


def test_thresholds_are_ordered(stats):
    t = stats.thresholds
    assert t["A"] < t["B"] < t["C"]


def test_candidates_are_nested(stats):
    img, _ = synthetic_tile(10)
    c = Proposer(stats.thresholds)(img)
    assert (c["A"] <= c["B"]).all() and (c["B"] <= c["C"]).all()


def test_agent_finds_the_scars_and_writes_a_trace(stats, tmp_path):
    img, mask = synthetic_tile(11)
    backend = ScriptedBackend()
    agent = BurnScarAgent(VLM(backend, tmp_path), stats)
    pred, trace = agent.run(img)
    assert tile_iou(pred, mask) > 0.8
    steps = [s["step"] for s in trace]
    assert steps[0] == "select" and steps[-2:] == ["stop", "summary"] and "review" in steps
    assert trace[-1]["vlm_calls"] == backend.calls
    assert all(s["zoomed"] for s in trace if s["step"] == "review")


def test_cache_makes_reruns_free(stats, tmp_path):
    img, _ = synthetic_tile(12)
    backend = ScriptedBackend()
    vlm = VLM(backend, tmp_path)
    a = BurnScarAgent(vlm, stats).run(img)[0]
    n = backend.calls
    b = BurnScarAgent(vlm, stats).run(img)[0]
    assert backend.calls == n and np.array_equal(a, b)


def test_replay_reads_the_cache_and_never_calls_the_api(stats, tmp_path):
    img, _ = synthetic_tile(10)
    live = VLM(ScriptedBackend(), tmp_path)
    first, trace = BurnScarAgent(live, stats).run(img)
    assert all(not e["cached"] for e in live.log) and len(live.log) == trace[-1]["vlm_calls"]

    replay = VLM(cache_only_backend, tmp_path, max_usd=0.0)          # same cache folder, no API behind it
    again, _ = BurnScarAgent(replay, stats).run(img)
    assert np.array_equal(first, again)
    assert replay.usage["api_calls"] == 0 and all(e["cached"] for e in replay.log)
    assert [e["key"] for e in replay.log] == [e["key"] for e in live.log]
    assert sum(e["tokens_in"] for e in replay.log) == live.usage["tokens_in"]

    other, _ = synthetic_tile(11, scars=((300, 300, 40),))            # a tile that was never asked about
    with pytest.raises(CacheMiss):
        BurnScarAgent(replay, stats).run(other)


def test_stop_rule_caps_the_calls(stats, tmp_path):
    img, _ = synthetic_tile(13, scars=[(60 + 90 * i, 60 + 90 * j, 20) for i in range(5) for j in range(5)])
    agent = BurnScarAgent(VLM(ScriptedBackend(), tmp_path), stats, AgentConfig(max_calls=4))
    _, trace = agent.run(img)
    assert trace[-1]["vlm_calls"] <= 4 and trace[-2]["why"] == "call budget spent"


def test_spectral_recheck_challenges_drops_of_low_nbr_regions(stats, tmp_path):
    img, _ = synthetic_tile(14)
    agent = BurnScarAgent(VLM(ScriptedBackend(decision="drop"), tmp_path), stats, AgentConfig(allow_zoom=False))
    _, trace = agent.run(img)
    reviews = [s for s in trace if s["step"] == "review"]
    assert reviews and all(s["rechecked"] for s in reviews if s["mean_nbr"] <= stats.ref["nbr_burn"][1])


def test_ablation_without_review_keeps_every_region(stats, tmp_path):
    img, _ = synthetic_tile(15)
    agent = BurnScarAgent(VLM(ScriptedBackend(decision="drop"), tmp_path), stats, AgentConfig(do_review=False))
    pred, trace = agent.run(img)
    assert trace[-1]["vlm_calls"] == 1 and pred.any()


def test_budget_guard(stats, tmp_path):
    img, _ = synthetic_tile(16)
    vlm = VLM(ScriptedBackend(), tmp_path, max_usd=0.0)
    vlm.usage["tokens_out"] = 10 ** 6                      # pretend we already spent money
    with pytest.raises(BudgetExceeded):
        BurnScarAgent(vlm, stats).run(img)


def test_metric_ignores_missing_pixels():
    mask = np.array([[1, 0, -1]])
    m = Meter().add(np.array([[True, True, True]]), mask)
    assert (m.tp, m.fp, m.fn) == (1, 1, 0) and m.iou == 0.5


def test_oracle_is_an_upper_bound(stats):
    img, mask = synthetic_tile(17)
    cands = Proposer(stats.thresholds)(img)
    best, _ = oracle_best(list(cands.values()), mask)
    assert all(tile_iou(best, mask) >= tile_iou(oracle_keep(c, mask, 8)[0], mask) for c in cands.values())


def test_grid_cells():
    m = cells_to_mask(["A1", "p16", "Z9", "bad"], grid=16, shape=(512, 512))
    assert m[:32, :32].all() and m[-32:, -32:].all() and m.sum() == 2 * 32 * 32
