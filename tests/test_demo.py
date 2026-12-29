"""Offline tests of the demo: synthetic tiles and a scripted VLM, no network and no API key needed."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from burnscar_agent import BurnScarAgent, VLM, single_pass, tile_iou
from burnscar_agent.demo import (Demo, DemoTile, build_pack, check_code_against_cache, check_pack, load_pack,
                                 pick_tiles, save_pack)
from burnscar_agent.spectral import TrainStats, scan_train
from test_agent import ScriptedBackend, synthetic_tile


class NoCalls:
    """A backend that fails the test if anything is sent."""
    def __call__(self, *a):
        raise AssertionError("replay must not call the VLM")


class Scripted(ScriptedBackend):
    """Like ScriptedBackend, plus an answer for the single-pass baseline; the first look drops a region,
    so the zoom, drop and spectral re-check paths all run."""
    def __call__(self, prompt, pngs, want_json):
        if '"burned_cells"' in prompt:
            self.calls += 1
            return json.dumps({"burned_cells": ["E5", "E6", "F5"]}), 100, 10
        if "spectral check disagrees" in prompt:
            self.calls += 1
            return json.dumps({"decision": "keep", "reason": "dark red, burned"}), 100, 10
        return super().__call__(prompt, pngs, want_json)


@pytest.fixture(scope="module")
def hist():
    return scan_train([synthetic_tile(s) for s in range(4)])


@pytest.fixture()
def recorded(hist, tmp_path):
    """A 'test run' on two synthetic tiles: its cache, traces and masks, like the test notebook saves them."""
    stats = TrainStats.from_histograms(hist)
    cache = tmp_path / "vlm_cache"
    vlm = VLM(Scripted(decision="drop"), cache)
    agent = BurnScarAgent(vlm, stats)
    tiles = [synthetic_tile(30), synthetic_tile(31, scars=((300, 300, 90), (100, 400, 30)))]
    out = []
    for i, (img, mask) in enumerate(tiles):
        pred, trace = agent.run(img)
        single = single_pass(vlm, stats, img)
        out.append(DemoTile(i, f"tile {i}", img, mask, trace, pred, single,
                            {"agent": round(tile_iou(pred, mask), 4), "single": round(tile_iou(single, mask), 4)},
                            round(100 * float((mask == 1).mean()), 2)))
    return stats, cache, out


def test_pack_round_trip_and_checks(hist, recorded, tmp_path):
    _, _, tiles = recorded
    pack = load_pack(save_pack(tmp_path / "pack.npz", hist, tiles, {"agent": 0.65, "single": 0.55, "n": 264}))
    assert list(pack.tiles) == [0, 1]
    assert np.array_equal(pack.tiles[1].img, tiles[1].img) and np.array_equal(pack.tiles[1].agent_mask, tiles[1].agent_mask)
    rows = check_pack(pack)
    assert all(r["agent IoU ok"] and r["single IoU ok"] and r["regions redrawn"] and r["calls add up"] for r in rows)


def test_replay_never_calls_the_vlm(hist, recorded, tmp_path):
    _, _, tiles = recorded
    demo = Demo(load_pack(save_pack(tmp_path / "pack.npz", hist, tiles)), backend=NoCalls())
    steps = list(demo.steps(1, "replay"))
    kinds = [s.kind for s in steps]
    assert kinds[:3] == ["input", "propose", "select"] and kinds[-3:] == ["baseline", "stop", "result"]
    assert "review" in kinds and "zoom" in kinds and "recheck" in kinds
    assert all(s.image is not None for s in steps if s.kind not in ("stop", "result")) and steps[-1].image is not None
    calls = sum(k in ("select", "review", "zoom", "recheck") for k in kinds)
    assert calls == tiles[1].trace[-1]["vlm_calls"] and demo.spent_usd == 0 and not demo.runs


def test_live_run_streams_every_call_and_uses_a_fresh_cache(hist, recorded, tmp_path):
    _, _, tiles = recorded
    backend = Scripted(decision="drop")
    demo = Demo(load_pack(save_pack(tmp_path / "pack.npz", hist, tiles)), backend=backend, live_dir=tmp_path / "live",
                log_file=tmp_path / "live_runs.jsonl")
    steps = [s for s in demo.steps(1, "live") if s.kind != "tick"]
    kinds = [s.kind for s in steps]
    assert "error" not in kinds and kinds[-1] == "result" and "baseline" in kinds
    run = demo.runs[0]
    assert run["api_calls"] == run["agent_calls"] + 1 == backend.calls
    assert run["iou_agent"] == tiles[1].reported["agent"]            # the scripted VLM answers like the recorded run
    first = backend.calls
    list(demo.steps(1, "live"))                                     # a second live run asks everything again
    assert backend.calls == 2 * first and len(demo.runs) == 2
    assert len((tmp_path / "live_runs.jsonl").read_text().splitlines()) == 2
    assert demo.spent_usd > 0


def test_live_budget_cap(hist, recorded, tmp_path):
    _, _, tiles = recorded
    demo = Demo(load_pack(save_pack(tmp_path / "pack.npz", hist, tiles)), backend=Scripted(), cap_usd=0.0)
    steps = list(demo.steps(0, "live"))
    assert [s.kind for s in steps] == ["error"] and "budget" in steps[0].text


def test_live_without_key_explains(hist, recorded, tmp_path):
    _, _, tiles = recorded
    steps = list(Demo(load_pack(save_pack(tmp_path / "pack.npz", hist, tiles))).steps(0, "live"))
    assert steps[0].kind == "error" and "API key" in steps[0].text


def test_code_matches_the_cache_of_the_recorded_run(hist, recorded, tmp_path):
    _, cache, tiles = recorded
    pack = load_pack(save_pack(tmp_path / "pack.npz", hist, tiles))
    rows, usage = check_code_against_cache(pack, cache)
    assert usage["api_calls"] == 0 and all(v is True for r in rows for k, v in r.items() if k != "tile")
    rows, usage = check_code_against_cache(pack, tmp_path / "empty_cache")    # misses are reported, nothing is sent
    assert usage["api_calls"] == 0 and rows[0]["agent: same mask as the test run"] == "not in cache"


def test_build_pack_from_test_outputs(hist, recorded, tmp_path):
    _, _, tiles = recorded
    agent_key, single_key = "Agent (final: v3)", "Single-pass VLM (baseline)"
    res = tmp_path / "results"
    res.mkdir()
    pd.DataFrame({"tile": [0, 1], "burned %": [t.burned_pct for t in tiles], "vlm calls": [t.trace[-1]["vlm_calls"] for t in tiles],
                  f"IoU {single_key}": [t.reported["single"] for t in tiles],
                  f"IoU {agent_key}": [t.reported["agent"] for t in tiles]}).to_csv(res / "test_per_tile.csv", index=False)
    np.savez_compressed(res / "test_masks.npz", **{agent_key: np.packbits(np.stack([t.agent_mask for t in tiles]), axis=-1),
                                                   single_key: np.packbits(np.stack([t.single_mask for t in tiles]), axis=-1)})
    (res / "test_traces.json").write_text(json.dumps({agent_key: [t.trace for t in tiles]}))
    pd.DataFrame({"IoU": [0.5475, 0.6503]}, index=[single_key, agent_key]).to_csv(res / "test_results.csv")
    np.savez(tmp_path / "stats.npz", **hist)

    class Data:
        def load(self, split, i):
            assert split == "test"
            return tiles[i].img, tiles[i].mask
    pack = load_pack(build_pack(Data(), res, tmp_path / "stats.npz", tmp_path / "demo" / "pack.npz", {1: "large", 0: "small"}))
    assert list(pack.tiles) == [1, 0] and pack.overall == {"agent": 0.6503, "single": 0.5475, "n": 2}
    assert all(all(v for k, v in r.items() if k not in ("tile", "label")) for r in check_pack(pack))


def test_whole_test_set_line_uses_two_decimals(hist, recorded, tmp_path):
    _, _, tiles = recorded
    pack = load_pack(save_pack(tmp_path / "pack.npz", hist, tiles, {"agent": 0.6503, "single": 0.5475, "n": 264}))
    summary = list(Demo(pack).steps(0, "replay"))[-1].summary
    assert "Whole test set (264 tiles, pooled IoU): agent 0.65 · single-pass VLM 0.55" in summary


def test_published_pack_is_consistent():
    """The pack shipped in demo/ (seven real test tiles): recorded masks give the recorded IoU, regions can be redrawn."""
    path = Path(__file__).resolve().parents[1] / "demo" / "demo_pack.npz"
    if not path.exists():
        pytest.skip("demo/demo_pack.npz is not in this checkout")
    pack = load_pack(path)
    assert len(pack.tiles) >= 3 and pack.overall
    for row in check_pack(pack):
        assert all(v for k, v in row.items() if k not in ("tile", "label")), row


def test_pick_tiles_keeps_the_showcase_and_adds_rules():
    t = pd.DataFrame({"tile": [75, 93, 243, 5, 6, 7], "burned %": [10, 3, 20, 30, 2, 40], "vlm calls": [4, 3, 6, 12, 2, 5],
                      "IoU a": [0.9, 0.1, 0.8, 0.7, 0.6, 0.9], "IoU s": [0.5, 0.4, 0.5, 0.1, 0.2, 0.8]})
    picks = pick_tiles(t, "IoU a", "IoU s")
    assert list(picks)[:3] == [243, 75, 93] and len(picks) == len(set(picks)) and set(picks) <= set(t["tile"])


def test_gradio_interface_runs_a_replay(hist, recorded, tmp_path):
    pytest.importorskip("gradio")
    _, _, tiles = recorded
    demo = Demo(load_pack(save_pack(tmp_path / "pack.npz", hist, tiles)), backend=NoCalls())
    ui = demo.app()
    fn = next(d.fn for d in ui.fns.values() if d.fn is not None and d.fn.__name__ == "run")
    last = list(fn(1, "replay", 0))[-1]
    status, _, log, result, summary, gallery = last
    assert "finished" in status and "5 · Stop" in log and "IoU on this tile" in summary
    # Pictures travel inside the page (data URIs), never as Gradio file links, which Colab cannot serve without a public link.
    assert result.startswith('<img class="demo-img"') and "data:image/jpeg;base64," in result
    assert gallery.count("data:image/jpeg;base64,") >= 4 and "file=" not in result + gallery
