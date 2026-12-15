"""Command-line evaluation.

Examples
    python -m burnscar_agent.run --split val --n 10 --systems single,tool,agent
    python -m burnscar_agent.run --split val --systems agent --selection vote --out results/val_vote
    python -m burnscar_agent.run --split test --allow-test --systems single,tool,agent,fixed_b,oracle

The API key is read from the GEMINI_API_KEY environment variable (or a .env file in the working folder).
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .agent import AgentConfig, BurnScarAgent
from .baselines import oracle_best, single_pass, tool_only
from .data import HLSBurnScars, download
from .metrics import paired_bootstrap, score, small_scar_tiles, tile_iou
from .spectral import TrainStats
from .tools import Proposer, filtered
from .vlm import VLM, gemini_backend

SYSTEMS = {
    "single": "Single-pass VLM (required baseline)",
    "tool": "Tool only (repaired candidate B)",
    "agent": "Agent",
    "fixed_b": "Ablation: always candidate B",
    "no_zoom": "Ablation: no zoom",
    "no_stats": "Ablation: no spectral numbers or re-check",
    "select_only": "Ablation: selection only (no review)",
    "oracle": "Oracle reviewer, top 8 (ceiling)",
}


def load_env(path=".env"):
    if os.path.exists(path):
        for line in open(path):
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def run_parallel(fn, tiles, label, workers, vlm=None):
    out, t0 = [None] * len(tiles), time.time()
    with ThreadPoolExecutor(workers) as ex:
        futures = {ex.submit(fn, img, mask): i for i, (img, mask) in enumerate(tiles)}
        for done, fut in enumerate(as_completed(futures), 1):
            out[futures[fut]] = fut.result()
            if done % 10 == 0 or done == len(tiles):
                cost = f", estimated spend ${vlm.spent():.2f}" if vlm else ""
                print(f"  {label}: {done}/{len(tiles)} tiles, {time.time() - t0:.0f}s{cost}")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--allow-test", action="store_true", help="required to open the locked test split")
    p.add_argument("--n", type=int, default=None, help="use only the first n tiles")
    p.add_argument("--systems", default="single,tool,agent,oracle", help="comma list of: " + ", ".join(SYSTEMS))
    p.add_argument("--selection", default="single", choices=["single", "vote", "spectral"])
    p.add_argument("--data", default=None, help="folder with the HLS parquet files (downloaded if not given)")
    p.add_argument("--out", default="results/run")
    p.add_argument("--cache", default="vlm_cache")
    p.add_argument("--max-usd", type=float, default=3.0)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args(argv)
    load_env()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ds = HLSBurnScars(a.data or download(), allow_test=a.allow_test)
    stats = TrainStats.load_or_scan(Path(a.cache).parent / f"train_stats_n{ds.size('train')}.npz", lambda: ds.tiles("train"))
    tiles = ds.tiles(a.split, a.n)
    small = small_scar_tiles(tiles)
    print(f"{a.split}: {len(tiles)} tiles ({len(small)} with small scars); NBR thresholds {stats.thresholds}")

    systems = [s.strip() for s in a.systems.split(",") if s.strip()]
    needs_vlm = any(s not in ("tool", "oracle") for s in systems)
    vlm = VLM(gemini_backend(), a.cache, max_usd=a.max_usd) if needs_vlm else None
    agent = BurnScarAgent(vlm, stats, AgentConfig(selection=a.selection)) if needs_vlm else None
    proposer = Proposer(stats.thresholds)

    preds, calls, traces = {}, {}, {}
    for s in systems:
        name = SYSTEMS[s] if s != "agent" else f"Agent ({a.selection} selection)"
        if s == "single":
            preds[name] = run_parallel(lambda img, m: single_pass(vlm, stats, img), tiles, name, a.workers, vlm)
            calls[name] = [1] * len(tiles)
        elif s == "tool":
            preds[name] = [tool_only(proposer, img) for img, _ in tiles]
            calls[name] = [0] * len(tiles)
        elif s == "oracle":
            preds[name] = [oracle_best(list(proposer(img).values()), m)[0] for img, m in tiles]
        else:
            ag = {"agent": agent, "fixed_b": agent and agent.with_config(fixed_choice="B"),
                  "no_zoom": agent and agent.with_config(allow_zoom=False),
                  "no_stats": agent and agent.with_config(use_stats=False, verify=False),
                  "select_only": agent and agent.with_config(do_review=False)}[s]
            res = run_parallel(ag.run, tiles, name, a.workers, vlm)
            preds[name] = [r[0] for r in res]
            calls[name] = [r[1][-1]["vlm_calls"] for r in res]
            traces[name] = [r[1] for r in res]

    rows = {}
    for name, pr in preds.items():
        rows[name] = score(pr, tiles, small)
        if name in calls:
            rows[name]["VLM calls / tile"] = round(float(np.mean(calls[name])), 2)
    table = pd.DataFrame(rows).T
    table.to_csv(out / "results.csv")
    print(table.to_string())

    names = list(preds)
    base = SYSTEMS["single"]
    agent_name = next((n for n in names if n.startswith("Agent")), None)
    if agent_name and base in preds:
        b = paired_bootstrap(preds[agent_name], preds[base], tiles)
        print(f"\n{agent_name} - single-pass: {b['difference']:+.4f} IoU, 95% interval [{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]")
        (out / "bootstrap.json").write_text(json.dumps(b, indent=2))

    per_tile = pd.DataFrame({"tile": range(len(tiles))})
    for name, pr in preds.items():
        per_tile[f"IoU {name}"] = [round(tile_iou(x, m), 4) for x, (_, m) in zip(pr, tiles)]
    per_tile.to_csv(out / "per_tile.csv", index=False)
    (out / "traces.json").write_text(json.dumps(traces))
    np.savez_compressed(out / "masks.npz", **{n: np.packbits(np.stack(pr).astype(bool), axis=-1) for n, pr in preds.items()})
    if vlm:
        print(f"\nVLM usage: {vlm.usage}, estimated spend ${vlm.spent():.2f} (before tax)")


if __name__ == "__main__":
    main()
