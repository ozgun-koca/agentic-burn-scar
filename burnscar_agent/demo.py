"""Live demo: the agent works through one HLS test tile step by step, next to the single-pass baseline.

Two modes
- replay: plays back the recorded test run (the run behind the reported numbers) from its saved trace and
  masks. No VLM client exists in this mode, so it cannot call the API and costs nothing.
- live: runs the baseline and the agent again with Gemini. Every run gets its own empty cache folder, so every
  answer is new, and the session stops making calls once its estimated spend reaches a cap.

The agent is not changed: a thin wrapper around the VLM reports every call as it happens.

    build_pack(dataset, results_dir, stats_file, "demo_pack.npz")   # once, before the presentation
    demo = Demo(load_pack("demo_pack.npz"), api_key=...)
    demo.launch()                       # Gradio interface (no public link)
    demo.show(243, "replay")            # the same steps inside a notebook, without Gradio
"""
import base64
import html
import json
import queue
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .agent import AgentConfig, BurnScarAgent
from .baselines import single_pass
from .metrics import tile_iou
from .spectral import TrainStats, nbr
from .tools import Proposer, components
from .views import GRID, cells_to_mask, grid_view, outline_view, select_view, zoom_view
from .vlm import VLM, BudgetExceeded, gemini_backend

TL_PER_USD = 55           # rough cost in Turkish lira per estimated dollar (exchange rate plus VAT, from our own bill)
DEFAULT_CAP_USD = 0.30    # live spending cap per session
STALL_SECONDS = 120       # give up waiting when Gemini has not answered for this long
SHOWCASE = {243: "walkthrough tile from the report", 75: "clear agent gain", 93: "failure case"}

FONT = cv2.FONT_HERSHEY_SIMPLEX
CYAN, WHITE, GREEN = (0, 229, 255), (255, 255, 255), (0, 230, 118)


# ---- the demo pack: a few test tiles with their recorded results, in one small file --------------------

@dataclass
class DemoTile:
    id: int
    label: str
    img: np.ndarray            # (512, 512, 6) float32 reflectance
    mask: np.ndarray           # (512, 512) int16 ground truth: 1 burn scar, 0 not burned, -1 missing
    trace: list                # the agent's recorded trace from the test run
    agent_mask: np.ndarray     # the agent's recorded prediction
    single_mask: np.ndarray    # the single-pass baseline's recorded prediction
    reported: dict             # recorded IoU on this tile: {"agent": ..., "single": ...}
    burned_pct: float


@dataclass
class DemoPack:
    stats: TrainStats
    tiles: dict                # id -> DemoTile, in display order
    overall: dict = field(default_factory=dict)   # pooled test IoU over all tiles: {"agent": ..., "single": ..., "n": ...}


def pick_tiles(per_tile, agent_col, single_col, extra=4):
    """The showcase tiles that exist in the table, plus up to `extra` picked by simple rules."""
    t = per_tile.set_index("tile")
    picks = {i: label for i, label in SHOWCASE.items() if i in t.index}
    gain = t[agent_col] - t[single_col]
    burned = t["burned %"] if "burned %" in t else None
    rules = []
    if burned is not None:
        rules.append(("biggest agent gain", gain[burned >= 5].sort_values(ascending=False)))
        rules.append(("small scar", gain[(burned > 0) & (burned < 5)].sort_values(ascending=False)))
        rules.append(("large fire", t[agent_col][burned >= 20].sort_values(ascending=False)))
    if "vlm calls" in t:
        rules.append(("stops at the 12-call cap", gain[t["vlm calls"] >= AgentConfig().max_calls].sort_values(ascending=False)))
    for label, ranked in rules[:extra]:
        for i in ranked.index:
            if int(i) not in picks:
                picks[int(i)] = label
                break
    return picks


def _key(names, prefix):
    return next(k for k in names if k.strip().startswith(prefix))


def build_pack(dataset, results_dir, stats_file, out_path, tiles=None):
    """Saves the chosen test tiles, the training statistics and the recorded results in one .npz file.

    `dataset` needs .load("test", i) (HLSBurnScars with allow_test=True); `results_dir` holds the test
    notebook's outputs: test_per_tile.csv, test_masks.npz, test_traces.json and test_results.csv.
    """
    import pandas as pd
    results_dir = Path(results_dir)
    per_tile = pd.read_csv(results_dir / "test_per_tile.csv")
    z = np.load(results_dir / "test_masks.npz")
    agent_key, single_key = _key(z.files, "Agent (final"), _key(z.files, "Single-pass")
    traces = json.loads((results_dir / "test_traces.json").read_text())[agent_key]
    tiles = tiles or pick_tiles(per_tile, f"IoU {agent_key}", f"IoU {single_key}")
    rows = per_tile.set_index("tile")

    agent_bits, single_bits = z[agent_key], z[single_key]       # packed bits, as the test notebook saved them
    arrays, entries = {}, []
    for i, label in tiles.items():
        img, mask = dataset.load("test", i)
        arrays[f"img_{i}"], arrays[f"mask_{i}"] = img.astype(np.float32), mask.astype(np.int16)
        arrays[f"agent_{i}"], arrays[f"single_{i}"] = agent_bits[i], single_bits[i]
        entries.append({"id": int(i), "label": label, "trace": traces[i],
                        "reported": {"agent": float(rows.loc[i, f"IoU {agent_key}"]), "single": float(rows.loc[i, f"IoU {single_key}"])},
                        "burned_pct": round(100 * float((mask == 1).mean()), 2)})
    overall = {}
    if (results_dir / "test_results.csv").exists():
        res = pd.read_csv(results_dir / "test_results.csv", index_col=0)
        res.index = res.index.str.strip()
        overall = {"agent": float(res.loc[agent_key.strip(), "IoU"]), "single": float(res.loc[single_key.strip(), "IoU"]),
                   "n": int(len(per_tile))}
    hist = dict(np.load(stats_file))
    arrays.update({f"hist_{k}": v for k, v in hist.items()})
    meta = {"tiles": entries, "overall": overall, "agent_key": agent_key, "single_key": single_key}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, meta=np.array(json.dumps(meta)), **arrays)
    return out_path


def save_pack(path, stats_hist, tiles, overall=None):
    """Lower-level writer (used by the tests): `tiles` is a list of DemoTile."""
    arrays = {f"hist_{k}": v for k, v in stats_hist.items()}
    entries = []
    for t in tiles:
        arrays[f"img_{t.id}"], arrays[f"mask_{t.id}"] = t.img, t.mask
        arrays[f"agent_{t.id}"] = np.packbits(t.agent_mask.astype(bool), axis=-1)
        arrays[f"single_{t.id}"] = np.packbits(t.single_mask.astype(bool), axis=-1)
        entries.append({"id": t.id, "label": t.label, "trace": t.trace, "reported": t.reported, "burned_pct": t.burned_pct})
    np.savez_compressed(path, meta=np.array(json.dumps({"tiles": entries, "overall": overall or {}})), **arrays)
    return Path(path)


def load_pack(path):
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    hist = {k[5:]: z[k] for k in z.files if k.startswith("hist_")}
    unpack = lambda a, shape: np.unpackbits(a, axis=-1, count=shape[1]).astype(bool)
    tiles = {}
    for e in meta["tiles"]:
        i = e["id"]
        mask = z[f"mask_{i}"]
        tiles[i] = DemoTile(i, e["label"], z[f"img_{i}"], mask, e["trace"], unpack(z[f"agent_{i}"], mask.shape),
                            unpack(z[f"single_{i}"], mask.shape), e["reported"], e["burned_pct"])
    return DemoPack(TrainStats.from_histograms(hist), tiles, meta.get("overall", {}))


def check_pack(pack):
    """Checks the replay data: recorded masks give the recorded IoU, the agent's regions can be redrawn
    from the tile, and the trace's call count adds up. Returns one row per tile."""
    proposer, rows = Proposer(pack.stats.thresholds), []
    for t in pack.tiles.values():
        tr = {s["step"]: s for s in t.trace}
        reviews = [s for s in t.trace if s["step"] == "review"]
        lab, comps = components(proposer(t.img)[tr["select"]["choice"]])
        boxes = {c["id"]: list(c["bbox"]) for c in comps}
        calls = (0 if tr["select"].get("fixed") else 1) + sum(1 + s["zoomed"] + s["rechecked"] for s in reviews)
        rows.append({"tile": t.id, "label": t.label,
                     "agent IoU ok": abs(tile_iou(t.agent_mask, t.mask) - t.reported["agent"]) < 1e-3,
                     "single IoU ok": abs(tile_iou(t.single_mask, t.mask) - t.reported["single"]) < 1e-3,
                     "regions redrawn": all(boxes.get(s["region"]) == list(s["bbox"]) for s in reviews),
                     "calls add up": calls == tr["summary"]["vlm_calls"]})
    return rows


class CacheMiss(RuntimeError):
    pass


def cache_only_backend(prompt, pngs, want_json):
    """A backend that never sends anything: every question must already be in the cache."""
    raise CacheMiss("not in the cache (nothing was sent to the API)")


def check_code_against_cache(pack, cache_dir):
    """Runs this repository's agent and baseline on the pack tiles against the test run's cache, with no API
    access. All questions cached and the same masks mean the code here is the code that was evaluated."""
    vlm = VLM(cache_only_backend, cache_dir, max_usd=0.0)
    agent, rows = BurnScarAgent(vlm, pack.stats), []
    for t in pack.tiles.values():
        row = {"tile": t.id}
        for name, run, recorded in (("single", lambda img: single_pass(vlm, pack.stats, img), t.single_mask),
                                    ("agent", lambda img: agent.run(img)[0], t.agent_mask)):
            try:
                row[f"{name}: same mask as the test run"] = bool(np.array_equal(run(t.img), recorded))
            except CacheMiss:
                row[f"{name}: same mask as the test run"] = "not in cache"
        rows.append(row)
    return rows, dict(vlm.usage)


# ---- pictures for the display (the VLM's own views come from views.py) -----------------------------------

def _header(img, text, h=30):
    out = np.zeros((img.shape[0] + h, img.shape[1], 3), np.uint8)
    out[h:] = img
    cv2.putText(out, text, (8, 21), FONT, 0.6, WHITE, 1, cv2.LINE_AA)
    return out


def _gap(h, w=8):
    return np.full((h, w, 3), 255, np.uint8)


def input_view(stats, img, size=512):
    """True colour next to the false colour the VLM gets."""
    tc = _header(cv2.resize(stats.true_colour(img), (size, size)), "True colour (red, green, blue)")
    fc = _header(cv2.resize(stats.false_colour(img), (size, size)), "False colour (SWIR2, NIR, red): what the VLM sees")
    return np.hstack([tc, _gap(tc.shape[0]), fc])


def chosen_view(view, choice, size=512):
    """Copy of the selection panel with the chosen candidate framed in green (display only)."""
    x, y = {"A": (size, 0), "B": (0, size), "C": (size, size)}[choice]
    out = view.copy()
    cv2.rectangle(out, (x + 3, y + 30), (x + size - 4, y + size - 4), GREEN, 6)    # below the panel's title bar
    cv2.putText(out, "chosen", (x + size - 92, y + 19), FONT, 0.6, GREEN, 2, cv2.LINE_AA)
    return out


def _overlay(fc, pred, gt=None, size=360):
    base = cv2.resize(fc, (size, size), interpolation=cv2.INTER_AREA)
    out = base.copy()
    p = cv2.resize(pred.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    sel = p.astype(bool)
    out[sel] = (0.45 * base[sel] + 0.55 * np.array(CYAN)).astype(np.uint8)
    cs, _ = cv2.findContours(p, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cs, -1, CYAN, 2, cv2.LINE_AA)
    if gt is not None:
        g = cv2.resize((gt == 1).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, WHITE, 1, cv2.LINE_AA)
    return out


def result_view(fc, gt, single, agent, iou_single, iou_agent, size=360):
    """Scene, ground truth, single-pass VLM and agent side by side, with a legend line."""
    panels = [_header(cv2.resize(fc, (size, size), interpolation=cv2.INTER_AREA), "Scene"),
              _header(_overlay(fc, gt == 1, None, size), "Ground truth"),
              _header(_overlay(fc, single, gt, size), f"Single-pass VLM   IoU {iou_single:.2f}"),
              _header(_overlay(fc, agent, gt, size), f"Agent   IoU {iou_agent:.2f}")]
    row = panels[0]
    for p in panels[1:]:
        row = np.hstack([row, _gap(row.shape[0]), p])
    legend = np.full((34, row.shape[1], 3), 255, np.uint8)
    cv2.rectangle(legend, (8, 10), (26, 26), CYAN, -1)
    cv2.putText(legend, "marked as burn scar", (34, 24), FONT, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.rectangle(legend, (230, 17), (262, 19), (0, 0, 0), -1)
    cv2.putText(legend, "white line on the image: ground-truth boundary", (270, 24), FONT, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([row, legend])


def picture_html(img, caption="", max_height=None):
    """An <img> tag with the picture inside it (base64 JPEG), with an optional caption.

    The interface sends pictures this way, not as Gradio image files: without a public link, Colab's
    proxy cannot serve Gradio's file links, and the pictures would show as broken.
    """
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    style = f' style="max-height:{max_height}px"' if max_height else ""
    tag = f'<img class="demo-img"{style} alt="{html.escape(caption)}" src="data:image/jpeg;base64,{base64.b64encode(buf.tobytes()).decode()}">'
    return f'<figure class="demo-fig">{tag}<figcaption>{html.escape(caption)}</figcaption></figure>' if caption else tag


def pictures_html(items):
    """A grid of captioned pictures: `items` is a list of (image, caption)."""
    return '<div class="demo-grid">' + "".join(picture_html(im, cap) for im, cap in items) + "</div>"


def _round3(x):
    """Three decimals, rounding halves up like the results table (0.5475 -> 0.548; '%.3f' would print 0.547)."""
    return str(Decimal(repr(float(x))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def _cells(mask, grid=GRID):
    h, w = mask.shape
    return int(mask.reshape(grid, h // grid, grid, w // grid).any(axis=(1, 3)).sum())


def _quote(reason, n=220):
    reason = " ".join(str(reason or "").split())
    if not reason:
        return ""
    return f" · “{reason[:n] + '…' if len(reason) > n else reason}”"


def _decision(ans):
    d = ans.get("decision")
    return d if d in ("keep", "drop", "zoom") else "keep (no clear answer)"


# ---- the steps --------------------------------------------------------------------------------------------

@dataclass
class Step:
    kind: str                         # input, propose, select, review, zoom, recheck, baseline, stop, result, error, tick
    text: str = ""                    # one Markdown paragraph for the log
    image: Optional[np.ndarray] = None
    caption: str = ""
    main: bool = True                 # show the image in the main panel (the baseline's goes to the gallery only)
    summary: str = ""                 # result only
    elapsed: float = 0.0              # tick only


class _Steps:
    """Turns the agent's progress into log lines; shared by replay and live so both read the same."""

    def __init__(self, pack, t):
        self.pack, self.t, self.stats = pack, t, pack.stats
        self.fc = self.stats.false_colour(t.img)
        self.n_map = nbr(t.img)
        self.cands = Proposer(self.stats.thresholds)(t.img)
        self.areas = {k: round(100 * float(v.mean()), 1) for k, v in self.cands.items()}
        self.calls, self.k, self.n_review, self.lab, self.comps = 0, 0, 0, None, []
        self.burn_median = self.stats.ref["nbr_burn"][1]

    def opening(self):
        yield Step("input", f"**Input** · real HLS test tile {self.t.id}: 512 × 512 pixels at 30 m (about 15 × 15 km), "
                            f"6 spectral bands. The VLM gets the false-colour picture, where burn scars look dark red.",
                   input_view(self.stats, self.t.img), "Input: true colour and false colour")
        a = self.areas
        yield Step("propose", f"**1 · Propose** (tool, no VLM) · three NBR thresholds give three candidate masks: "
                              f"A (strict) {a['A']}%, B (medium) {a['B']}%, C (loose) {a['C']}% of the tile",
                   select_view(self.fc, self.cands), "Step 1: candidates A, B, C (the picture the VLM gets in step 2)")

    def select(self, choice, reason):
        self.calls += 1
        self.lab, self.comps = components(self.cands[choice])
        self.n_review = min(AgentConfig().top_k, len(self.comps))
        more = (f"{len(self.comps)} region(s) in {choice}; the agent reviews the {self.n_review} largest one by one"
                if self.comps else f"candidate {choice} has no region large enough, so there is nothing to review")
        return Step("select", f"**2 · Select** (VLM call {self.calls}) · picked candidate **{choice}**{_quote(reason)}  \n{more}",
                    chosen_view(select_view(self.fc, self.cands), choice), f"Step 2: the VLM picked candidate {choice}")

    def _region(self, region_id):
        return None if self.lab is None or region_id is None else self.lab == region_id

    def review(self, decision, reason, area=None, mean_nbr=None, region_id=None, image=None):
        self.calls += 1
        self.k += 1
        stats = f"{area}% of the tile, mean NBR {mean_nbr}, " if area is not None else ""
        region = self._region(region_id)
        if image is None and region is not None:
            image = outline_view(self.fc, region)
        return Step("review", f"**3 · Review region {self.k} of {self.n_review}** (VLM call {self.calls}) · {stats}"
                              f"answer: **{decision}**{_quote(reason)}",
                    image, f"Step 3: region {self.k} of {self.n_review}")

    def zoom(self, decision, reason, region_id=None, bbox=None, image=None):
        self.calls += 1
        region = self._region(region_id)
        if image is None and region is not None:
            image = zoom_view(self.fc, self.n_map, region, bbox)
        return Step("zoom", f"&nbsp;&nbsp;&nbsp;↳ **zoom tool** (VLM call {self.calls}) · magnified view with the NBR map · "
                            f"answer: **{decision}**{_quote(reason)}",
                    image, f"Zoom tool on region {self.k}")

    def recheck(self, decision, reason, mean_nbr, region_id=None, bbox=None, image=None):
        self.calls += 1
        region = self._region(region_id)
        if image is None and region is not None:
            image = zoom_view(self.fc, self.n_map, region, bbox)
        return Step("recheck", f"&nbsp;&nbsp;&nbsp;↳ **4 · Spectral check** · the VLM wanted to drop a region with mean NBR {mean_nbr}, "
                               f"at or below the burn-scar median ({self.burn_median}), so it is asked again (VLM call {self.calls}) · "
                               f"final answer: **{decision}**{_quote(reason)}",
                    image, f"Spectral check on region {self.k}")

    def baseline(self, cells):
        return Step("baseline", f"**Baseline** · single-pass VLM, one call on a {GRID} × {GRID} grid · marked {cells} of {GRID * GRID} cells",
                    grid_view(self.fc), "Baseline: the single picture the single-pass VLM gets", main=False)

    def stop(self, why, calls):
        return Step("stop", f"**5 · Stop** · {why} · {calls} VLM call(s) for the agent")

    def result(self, agent_mask, single_mask, extra=""):
        t = self.t
        ia, isg = tile_iou(agent_mask, t.mask), tile_iou(single_mask, t.mask)
        lines = [f"**IoU on this tile** (overlap with the ground truth, higher is better): agent **{ia:.2f}** · single-pass VLM **{isg:.2f}**"]
        if extra:
            lines.append(extra)
        o = self.pack.overall
        if o:
            lines.append(f"Whole test set ({o.get('n', 264)} tiles, pooled IoU): agent {_round3(o['agent'])} · single-pass VLM {_round3(o['single'])}")
        if (t.mask == 1).sum() == 0:
            lines.append("This tile has no burned pixels in the label, so a prediction with nothing in it scores 1.0.")
        img = result_view(self.fc, t.mask, single_mask, agent_mask, isg, ia)
        return Step("result", f"**Result** · agent {ia:.2f} vs single-pass {isg:.2f}", img, "Result", summary="  \n".join(lines))


def replay_steps(pack, tile_id):
    """The recorded test run of one tile, as steps. Uses only saved data: no VLM, no API."""
    t = pack.tiles[tile_id]
    s = _Steps(pack, t)
    yield from s.opening()
    sel = next(e for e in t.trace if e["step"] == "select")
    yield s.select(sel["choice"], sel.get("reason", ""))
    for e in t.trace:
        if e["step"] != "review":
            continue
        # The trace keeps only the last answer's reason, so it is shown with the last call on this region.
        last = "recheck" if e["rechecked"] else "zoom" if e["zoomed"] else "review"
        why = {last: e.get("reason", "")}
        yield s.review("zoom" if e["zoomed"] else e["first decision"], why.get("review", ""),
                       e["area_pct"], e["mean_nbr"], e["region"])
        if e["zoomed"]:
            yield s.zoom(e["first decision"], why.get("zoom", ""), e["region"], e["bbox"])
        if e["rechecked"]:
            yield s.recheck(e["decision"], why.get("recheck", ""), e["mean_nbr"], e["region"], e["bbox"])
    yield s.baseline(_cells(t.single_mask))
    stop = next(e for e in t.trace if e["step"] == "stop")
    summary = next(e for e in t.trace if e["step"] == "summary")
    yield s.stop(stop["why"], summary["vlm_calls"])
    yield s.result(t.agent_mask, t.single_mask, "Replay of the recorded test run: the same answers and masks as in the report.")


class _Recorder:
    """Wraps a VLM: forwards each call unchanged and puts a copy of it on a queue for the display."""

    def __init__(self, vlm, q, who):
        self.vlm, self.q, self.who = vlm, q, who

    def __call__(self, prompt, images=(), want_json=True, tag=""):
        ans = self.vlm(prompt, images, want_json=want_json, tag=tag)
        self.q.put(("call", self.who, tag, prompt, [np.asarray(im) for im in images], ans))
        return ans


_REVIEW = re.compile(r"area ([-\d.]+)% of the tile, mean NBR ([-\d.]+)")
_RECHECK = re.compile(r"mean NBR inside the outline is ([-\d.]+)")


class Demo:
    """Holds the pack, the live budget and the log of live runs; makes the Gradio interface."""

    def __init__(self, pack, api_key=None, backend=None, cap_usd=DEFAULT_CAP_USD, live_dir=None, log_file=None):
        self.pack, self.api_key, self._backend, self.cap_usd = pack, api_key, backend, cap_usd
        self.runs, self._vlms = [], []    # every live VLM of this session, so the budget also counts calls still running
        self.live_dir = Path(live_dir or tempfile.mkdtemp(prefix="live_runs_"))
        self.log_file = Path(log_file) if log_file else None

    # ---- budget --------------------------------------------------------------------------------------
    @property
    def spent_usd(self):
        return sum(v.spent() for v in self._vlms)

    def budget_left(self):
        return max(self.cap_usd - self.spent_usd, 0.0)

    def budget_text(self):
        left = self.budget_left()
        return (f"Live budget left this session: ${left:.2f} (about {left * TL_PER_USD:.0f} TL) of ${self.cap_usd:.2f}. "
                f"Replay is always free.")

    def _backend_or_none(self):
        if self._backend is None and self.api_key:
            self._backend = gemini_backend(self.api_key)
        return self._backend

    # ---- steps ---------------------------------------------------------------------------------------
    def steps(self, tile_id, mode="replay", delay=0.0):
        """Yields Step objects. Replay waits `delay` seconds between steps; live shows the calls as they happen."""
        tile_id = int(tile_id)
        if tile_id not in self.pack.tiles:
            yield Step("error", f"**Error** · tile {tile_id} is not in the demo pack.")
            return
        if mode == "replay":
            for step in replay_steps(self.pack, tile_id):
                yield step
                if delay and step.kind != "result":
                    time.sleep(delay)
        else:
            yield from self._live_steps(tile_id)

    def _live_steps(self, tile_id):
        backend = self._backend_or_none()
        if backend is None:
            yield Step("error", "**Error** · live mode needs the Gemini API key (Colab Secrets: GEMINI_API_KEY). Replay works without it.")
            return
        if self.budget_left() <= 0:
            yield Step("error", f"**Live budget used up** for this session (cap ${self.cap_usd:.2f}). Replay still works.")
            return
        t, t0 = self.pack.tiles[tile_id], time.time()
        run_dir = self.live_dir / f"run_{len(self.runs) + 1:03d}_tile{tile_id}_{int(t0)}"
        vlm = VLM(backend, run_dir, max_usd=self.budget_left())    # empty folder: every answer is new
        self._vlms.append(vlm)
        q = queue.Queue()
        agent = BurnScarAgent(_Recorder(vlm, q, "agent"), self.pack.stats)
        base_vlm = _Recorder(vlm, q, "baseline")

        def work(who, fn):
            try:
                q.put(("done", who, fn()))
            except Exception as e:  # noqa: BLE001 - shown in the interface
                q.put(("error", who, e))
        threading.Thread(target=work, args=("agent", lambda: agent.run(t.img)), daemon=True).start()
        threading.Thread(target=work, args=("baseline", lambda: single_pass(base_vlm, self.pack.stats, t.img)), daemon=True).start()

        s = _Steps(self.pack, t)
        yield from s.opening()
        results, error, last = {}, None, time.time()
        while len(results) < 2 and error is None:
            try:
                msg = q.get(timeout=0.5)
            except queue.Empty:
                if time.time() - last > STALL_SECONDS:
                    error = f"no answer from Gemini for {STALL_SECONDS} s"
                    break
                yield Step("tick", elapsed=time.time() - t0)
                continue
            last = time.time()
            kind, who = msg[0], msg[1]
            if kind == "done":
                results[who] = msg[2]
            elif kind == "error":
                e = msg[2]
                error = "the live budget for this session is used up" if isinstance(e, BudgetExceeded) else f"{type(e).__name__}: {str(e)[:300]}"
            else:
                _, _, tag, prompt, images, ans = msg
                image = images[0] if images else None
                if tag == "single_pass":
                    yield s.baseline(_cells(cells_to_mask(ans.get("burned_cells", []), shape=t.mask.shape)))
                elif tag == "select":
                    choice = ans.get("choice") if ans.get("choice") in s.cands else "B"
                    yield s.select(choice, ans.get("reason", ""))
                elif tag == "review":
                    m = _REVIEW.search(prompt)
                    yield s.review(_decision(ans), ans.get("reason", "") if _decision(ans) != "zoom" else "",
                                   *(m.groups() if m else (None, None)), image=image)
                elif tag == "review_zoom":
                    yield s.zoom(_decision(ans), ans.get("reason", ""), image=image)
                elif tag == "recheck":
                    m = _RECHECK.search(prompt)
                    yield s.recheck(_decision(ans), ans.get("reason", ""), m.group(1) if m else "?", image=image)

        spent = vlm.spent()
        record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "tile": tile_id, "seconds": round(time.time() - t0, 1),
                  "api_calls": vlm.usage["api_calls"], "spent_usd": round(spent, 4), "error": error,
                  "recorded_iou": t.reported}
        if error:
            self._log(record)
            yield Step("error", f"**Live run stopped** · {error}. Switch to replay to show the recorded run.")
            return
        mask, trace = results["agent"]
        stop, summary = trace[-2], trace[-1]
        yield s.stop(stop["why"], summary["vlm_calls"])
        r = t.reported
        extra = (f"Recorded test run on this tile: agent {r['agent']:.2f} · single-pass {r['single']:.2f}. "
                 f"A live run can differ a little: the VLM does not answer exactly the same way every time.  \n"
                 f"This live run: {vlm.usage['api_calls']} API calls ({summary['vlm_calls']} agent + 1 baseline), "
                 f"{time.time() - t0:.0f} s, estimated cost ${spent:.3f} (about {spent * TL_PER_USD:.1f} TL)")
        step = s.result(mask, results["baseline"], extra)
        record.update({"iou_agent": round(tile_iou(mask, t.mask), 4), "iou_single": round(tile_iou(results["baseline"], t.mask), 4),
                       "agent_calls": summary["vlm_calls"], "choice": summary["choice"], "stop": stop["why"], "trace": trace})
        self._log(record)
        yield step

    def _log(self, record):
        self.runs.append(record)
        if self.log_file:
            try:
                self.log_file.parent.mkdir(parents=True, exist_ok=True)
                with open(self.log_file, "a") as f:
                    f.write(json.dumps(record) + "\n")
            except OSError:
                pass

    # ---- notebook fallback -----------------------------------------------------------------------------
    def show(self, tile_id, mode="replay", delay=0.0, width=640):
        """Prints the same steps in a notebook, with the pictures, without Gradio."""
        from IPython.display import Image, Markdown, display
        for step in self.steps(tile_id, mode, delay):
            if step.kind == "tick":
                continue
            display(Markdown(step.text))
            if step.image is not None:
                # JPEG keeps a saved notebook small (PNG pictures of one run add up to about 15 MB)
                jpg = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(step.image), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
                display(Image(data=jpg.tobytes(), format="jpeg", width=width if step.kind != "result" else None))
            if step.summary:
                display(Markdown(step.summary))

    # ---- Gradio interface ------------------------------------------------------------------------------
    CSS = """
    .step-log p, .step-log li {font-size: 17px !important; line-height: 1.5 !important; margin: 0 0 9px 0;}
    #status {font-size: 15px;}
    .demo-img {display: block; max-width: 100%; height: auto; margin: 0 auto;}
    .demo-main {min-height: 480px; display: flex; align-items: center; justify-content: center;}
    .demo-grid {display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; align-items: start;}
    .demo-fig {margin: 0;}
    .demo-fig figcaption {font-size: 14px; text-align: center; padding: 4px 0 0 0;}
    """
    # Keeps the newest step of the log in view while a run adds lines.
    JS = """() => {
      const stick = () => document.querySelectorAll('.step-log, .step-log *').forEach(el => {
        if (el.scrollHeight > el.clientHeight + 2) el.scrollTop = el.scrollHeight;
      });
      new MutationObserver(stick).observe(document.body, {childList: true, subtree: true, characterData: true});
    }"""

    def app(self):
        import gradio as gr
        tiles = list(self.pack.tiles.values())
        choices = [(f"{t.id} · {t.label} ({t.burned_pct:.1f}% burned)", t.id) for t in tiles]

        def run(tile_id, mode, delay):
            lines, gallery, t0 = [], [], time.time()
            name = "Live run with Gemini" if mode == "live" else "Replay of the recorded test run"
            keep = gr.update()
            yield f"**{name}** · tile {tile_id} · starting…", "", "", "", "", ""
            for step in self.steps(tile_id, mode, delay):
                if step.kind == "tick":
                    yield (f"**{name}** · tile {tile_id} · waiting for Gemini · {step.elapsed:.0f} s", keep, keep, keep, keep, keep)
                    continue
                if step.text:
                    lines.append(step.text)
                if step.image is not None and step.kind != "result":
                    gallery.append((step.image, step.caption))
                log = "\n\n".join(lines)
                if step.kind == "result":
                    done = f"**{name}** · tile {tile_id} · finished in {time.time() - t0:.0f} s. {self.budget_text()}"
                    yield done, keep, log, picture_html(step.image), step.summary, pictures_html(gallery)
                elif step.kind == "error":
                    yield f"{step.text}  \n{self.budget_text()}", keep, log, keep, keep, pictures_html(gallery)
                else:
                    main = picture_html(step.image, max_height=480) if (step.image is not None and step.main) else keep
                    yield f"**{name}** · tile {tile_id} · {time.time() - t0:.0f} s", main, log, keep, keep, keep

        with gr.Blocks(title="Agentic burn-scar segmentation · demo", analytics_enabled=False) as ui:
            gr.Markdown("## Agentic burn-scar segmentation · demo\n"
                        "A vision-language model (Gemini) works with spectral tools on real HLS satellite tiles: "
                        "propose → select → review (zoom, spectral check) → stop. The single-pass VLM baseline runs on the same tile.")
            with gr.Row():
                tile = gr.Dropdown(choices, value=tiles[0].id if tiles else None, label="Test tile", scale=3)
                mode = gr.Radio([("Replay recorded test run (free)", "replay"), ("Live run with Gemini", "live")],
                                value="replay", label="Mode", scale=3)
                delay = gr.Slider(0, 4, value=1.5, step=0.5, label="Replay: seconds per step", scale=2)
                go = gr.Button("Run", variant="primary", scale=1)
            status = gr.Markdown(self.budget_text(), elem_id="status")
            with gr.Row():
                with gr.Column(scale=3):
                    gr.Markdown("**What the VLM is looking at**")
                    current = gr.HTML(elem_classes="demo-main")      # pictures go inline, see picture_html
                with gr.Column(scale=2):
                    gr.Markdown("**What the agent did**")
                    log = gr.Markdown(elem_classes="step-log", max_height=480)
            gr.Markdown("**Result**")
            result = gr.HTML()
            summary = gr.Markdown()
            with gr.Accordion("Every picture of this run", open=False):
                gallery = gr.HTML()
            go.click(run, [tile, mode, delay], [status, current, log, result, summary, gallery], concurrency_limit=1)
        return ui

    def launch(self, **kwargs):
        """Starts the interface without a public link (share=False): only the person running the notebook can open it."""
        import gradio as gr
        kwargs.setdefault("share", False)
        kwargs.setdefault("ssr_mode", False)
        kwargs.setdefault("height", 1300)
        kwargs.setdefault("footer_links", [])
        return self.app().launch(theme=gr.themes.Default(), css=self.CSS, js=self.JS, **kwargs)
