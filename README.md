# Agentic Wildfire Burn-Scar Segmentation with Spectral Verification

By Özgün Serergün Koca and Selman Erenoğlu.

A vision-language model (VLM) does not segment burn scars well when asked once. This project wraps one in a
small agent: a spectral tool proposes candidate masks, the VLM chooses among them and reviews each region,
and a spectral check challenges the VLM when it wants to drop a region that measures like a burn scar.
Nothing is trained. The only things taken from the training set are histogram statistics: three NBR
thresholds and the reference values quoted in the prompts.

![The agent on one test tile](docs/figures/fig2_walkthrough.png)

## How the agent works

```mermaid
flowchart LR
    T[HLS tile<br/>6 bands, 512x512] --> P[1. Propose<br/>tool: NBR at 3 thresholds<br/>+ closing and hole filling]
    P --> S[2. Select<br/>VLM picks candidate<br/>A, B or C]
    S --> R[3. Review<br/>VLM: keep / drop / zoom<br/>for the 8 largest regions]
    R -- zoom --> Z[tool: magnified view<br/>false colour + NBR] --> R
    R -- drop, but NBR is burn-like --> V[4. Verify<br/>spectral re-check:<br/>VLM looks again] --> R
    R --> E[5. Stop<br/>all regions decided<br/>or 12 VLM calls]
    E --> M[final mask + trace]
```

| Step | Who | What |
|---|---|---|
| Propose | tool | NBR = (NIR − SWIR2) / (NIR + SWIR2) below a strict (A), medium (B) and loose (C) threshold, each repaired with a 12-pixel closing and hole filling |
| Select | VLM | Sees a 2×2 panel (scene, A, B, C) in false colour and picks the candidate that matches the burn scars best |
| Review | VLM | For each of the 8 largest regions: sees the outline plus measured NBR / NDVI and training reference values, answers keep, drop or zoom |
| Zoom | tool | Magnified crop of the region in false colour next to its NBR map |
| Verify | tool + VLM | If the VLM drops a region whose mean NBR is at or below the median NBR of labelled burn-scar pixels, the tool sends its measurements back and the VLM decides again |
| Stop | rule | Every reviewed region has a decision, or the tile used 12 VLM calls |

The agent never sees the labels. Every step is recorded in a trace (choice, reasons, measurements, decisions).

**Baseline:** the same VLM, one call per tile, marks the burned cells of a 16×16 grid drawn on the tile.

## Data and metric

- [IBM–NASA HLS Burn Scars](https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars): 6-band Harmonized Landsat Sentinel-2 tiles, 512×512 at 30 m.
- Split (same as our earlier project SatRisk-Net): the Hugging Face train split is shuffled with seed 42 into 459 train and 81 validation tiles. The 264 test tiles were opened once, for the final evaluation.
- Licence of the dataset: CC BY 4.0. `demo/demo_pack.npz` redistributes seven of its test tiles for the demo.
- Metric: IoU of the burn class, pooled over all pixels of all tiles; pixels labelled −1 (missing) are ignored. We also report IoU on tiles whose burned share is under 5% ("small scars").

## Results

### Validation (81 tiles), used for every design decision

The table is the run of notebook 04. Notebooks 03 and 05 hold another, independent run of the same pipeline:
0.476 for the baseline, 0.620 for v2 and 0.624 for v3. The difference between the two runs is the run-to-run noise.

| System | IoU | Precision | Recall | IoU small scars | VLM calls / tile |
|---|---|---|---|---|---|
| Single-pass VLM (baseline) | 0.480 | 0.897 | 0.508 | 0.322 | 1.00 |
| Tool only (repaired candidate B) | 0.436 | 0.576 | 0.642 | 0.189 | 0 |
| Agent without spectral re-check (v2) | 0.611 | 0.929 | 0.641 | 0.401 | 3.70 |
| **Agent (v3)** | **0.616** | 0.928 | 0.647 | **0.422** | 3.95 |
| Ablation: no zoom | 0.611 | 0.928 | 0.641 | 0.435 | 3.67 |
| Ablation: no spectral numbers or re-check | 0.613 | 0.938 | 0.639 | 0.426 | 3.89 |
| Ablation: always candidate B (no VLM selection) | 0.541 | 0.820 | 0.614 | 0.334 | 3.99 |
| Ablation: selection only (no review) | 0.604 | 0.890 | 0.653 | 0.402 | 1.00 |
| Oracle reviewer (labels, top 8): ceiling of this design | 0.737 | 0.933 | 0.779 | 0.529 | – |
| U-Net, trained (SatRisk-Net, reference) | 0.831 | 0.900 | 0.916 | 0.726 | – |
| DeepLabV3+, trained (SatRisk-Net, reference) | 0.835 | 0.909 | 0.911 | 0.757 | – |

What we learned on validation:

- The agent beats the single-pass baseline by about 0.13 IoU. Two independent runs of the same pipeline moved IoU by about 0.01, so differences of that size are noise.
- Most of the agent's value comes from the **selection** step: removing it costs 0.075 IoU. With perfect review of the chosen candidate the agent would reach only 0.634; the rest of the gap to the oracle (0.737) is selection error.
- On validation the **spectral re-check** changed little (+0.005; +0.02 on small scars). It rescues some scars that the VLM dismissed as rock or fields, and it also brings back some fields. On the test set its effect was larger (see below).
- The training-free agent stays well below last year's trained networks, as expected; it needs no labelled training run.

### Test (264 tiles)

Opened once, with every setting frozen on validation (`notebooks/06_test_set_evaluation.ipynb`).

| System | IoU | Precision | Recall | IoU small scars | VLM calls / tile |
|---|---|---|---|---|---|
| Single-pass VLM (baseline) | 0.547 | 0.897 | 0.584 | 0.279 | 1.00 |
| Tool only (repaired candidate B) | 0.512 | 0.649 | 0.707 | 0.219 | 0 |
| **Agent (v3)** | **0.650** | 0.932 | 0.683 | **0.435** | 4.08 |
| Ablation: always candidate B (no VLM selection) | 0.587 | 0.823 | 0.672 | 0.334 | 4.03 |
| Ablation: selection only (no review) | 0.641 | 0.897 | 0.692 | 0.431 | 1.00 |
| Agent's selection + perfect review (analysis, labels) | 0.677 | 0.971 | 0.691 | 0.496 | – |
| Oracle reviewer (labels, top 8): ceiling of this design | 0.748 | 0.953 | 0.777 | 0.536 | – |
| U-Net, trained (SatRisk-Net, reference) | 0.795 | 0.865 | 0.908 | 0.620 | – |
| DeepLabV3+, trained (SatRisk-Net, reference) | 0.833 | 0.904 | 0.914 | 0.731 | – |

![Main test results](docs/figures/fig1_main_results.png)

Paired bootstrap over test tiles (2000 resamples), difference in pooled IoU:

| Comparison | Difference | 95% interval |
|---|---|---|
| Agent − single-pass VLM | +0.103 | [+0.039, +0.154] |
| Agent − tool only | +0.139 | [+0.077, +0.197] |
| Agent − agent without VLM selection | +0.063 | [+0.030, +0.098] |
| Agent − agent without review | +0.009 | [+0.000, +0.020] |

Differences are computed before rounding.

![Per tile](docs/figures/fig4_per_tile.png)

- The agent is better than the single-pass baseline on 175 tiles, worse on 49 and equal on 40; on small scars it reaches 0.435 against 0.279. F1 is 0.788 against 0.708.
- Selection picked the best candidate on 68% of tiles (always B would be right on 40%). Review decisions were right 76% of the time (keeping everything: 43%); the zoom tool was used in 18% of reviews.
- The spectral re-check challenged 87 drops. The VLM changed its mind on 39; only 9 of those regions were truly burned, but they were large scars, while the 30 wrong reversals were small regions. Counted by area the re-check helps: without it (first decisions kept) test IoU would be 0.619 instead of 0.650. Of the 48 drops the VLM upheld, 43 were right.
- Error attribution on test (labels used after the run): fixing false drops would add 0.007, false keeps 0.019, all review errors 0.027, and perfect selection plus review 0.098. As on validation, selection is where most headroom is.
- Mean 4.1 VLM calls per tile (median 3); 9 of 264 tiles were stopped by the 12-call cap. The test run made about 2,000 new calls for about 5.4 USD before tax: about 0.008 USD per tile for the agent, and about the same for the single-pass baseline.
- Our evaluation reproduces last year's trained DeepLabV3+ result (0.833 here, 0.830–0.843 in the SatRisk-Net report).

![Error attribution](docs/figures/fig5_error_attribution.png)
![Decisions](docs/figures/fig6_decisions.png)
![Examples](docs/figures/fig3_examples.png)

## Repository layout

```
burnscar_agent/        the method as a package (same logic as the notebooks; checked on synthetic tiles to give identical masks, decisions and VLM prompts)
  data.py              dataset download, fixed split, test-set lock
  spectral.py          NBR, NDVI, training histograms, thresholds, false-colour composite
  tools.py             candidate proposal, region splitting, measurements
  views.py             the images sent to the VLM (selection panel, outline, zoom, grid)
  prompts.py           every prompt
  vlm.py               Gemini client with on-disk cache, retries and a spending limit
  agent.py             the agent loop and its ablation switches
  baselines.py         single-pass baseline, tool only, oracle ceilings
  metrics.py           pooled IoU / F1, small-scar subset, paired bootstrap
  run.py               command-line evaluation
  demo.py              the live demo: replay of the recorded test run, or a live run, step by step (Gradio)
notebooks/             00: the main notebook (all results, replayed); 01-08: the experiments in the order they were run (outputs included) and the demo
demo/                  demo_pack.npz: seven test tiles with their recorded results, for the demo's replay mode
recorded_run/          the one-time test run: every VLM answer (vlm_cache.zip) and the saved outputs (test_outputs.zip)
tests/                 offline tests with synthetic tiles and a scripted VLM
```

| Notebook | Content |
|---|---|
| 00 | **Main notebook** (English): baseline, agent and ablations on the 264 test tiles, metric with bootstrap intervals, error analysis, API cost. Replays the recorded answers, so it needs no API key |
| 01 | Data, training statistics, NBR baseline, oracle ceilings, first VLM calls |
| 02 | Proposal-tool experiments (two-index rules, closing, k-means) and last year's trained models |
| 03 | Full validation run: single-pass baseline and agent v2, decision analysis, cost |
| 04 | Agent v3 (spectral re-check), counterfactual error attribution, four ablations |
| 05 | Selection step: headroom analysis, voting and spectral selection |
| 06 | One-time test-set evaluation with bootstrap confidence intervals |
| 07 | Figures from the saved test outputs (no API calls) |
| 08 | Demo: the agent step by step on chosen test tiles, next to the single-pass baseline |

## Running it

**Reproduce the results without an API key:** open `notebooks/00_main_results.ipynb` (in Colab or locally) and run all.
It clones this repository, downloads the dataset and runs the whole pipeline again on the test tiles; each question to the
VLM is answered from `recorded_run/vlm_cache.zip`, so nothing is sent to the API. At the end it compares its numbers with
the reported ones. Two live modes (`live_sample`, `live_full`) call Gemini with your own key, read from the environment
variable `GEMINI_API_KEY` or from Colab Secrets.

Replay needs **OpenCV 4**: the cache key covers the image bytes, and OpenCV 5 draws the text labels in two of the pictures
differently. The main notebook and the demo notebook install OpenCV 4 into a separate folder when the runtime has another
major version; `requirements.txt` asks for OpenCV 4 as well.

**The development notebooks in Colab (what we used):** open a notebook, add your Gemini API key under Secrets (key icon) as `GEMINI_API_KEY`,
and run all. A CPU runtime is enough. Results and the VLM cache go to Google Drive.

Notes on the notebooks:

- The explanations of notebooks 01 to 08 are written in Turkish; code, outputs and figures are in English. Notebook 00 is in English.
- They are kept exactly as they ran, with all outputs, so every number in this README can be traced to a cell.
- The trained reference rows (U-Net, DeepLabV3+) need the weights trained in our earlier project
  [SatRisk-Net](https://github.com/ozgun-koca/SatRisk-Net). They are not published in either repository (available from the
  authors); place `hls_satrisk_models.zip` in `aid401_agentic/models/` on Drive. Without it those rows are skipped and
  everything else still runs.

**Locally:**

```bash
pip install -r requirements.txt
cp .env.example .env          # then put your own key into .env
python -m burnscar_agent.run --split val --n 10 --systems single,tool,agent
pip install pytest && pytest -q   # offline tests, no key needed
```

`--selection vote` or `--selection spectral` switches the selection step; `--systems` also accepts
`fixed_b`, `no_zoom`, `no_stats`, `select_only` and `oracle`. The test split needs `--allow-test`.

**Cost:** every answer is cached on disk, keyed by model, thinking level, prompt and image bytes, so reruns
are free and reproducible. A fresh validation run of the baseline and the agent made about 390 calls and cost
about 1.2 USD before tax with `gemini-3.8-flash` at low thinking (prices of December 2026).

## Demo

`notebooks/08_demo.ipynb` opens a small Gradio interface in Colab. Pick a test tile and press Run: the left
panel shows each picture the VLM looks at, the right panel logs every step (propose, select, review, zoom,
spectral check, stop), and the result row puts the ground truth, the single-pass baseline and the agent side by side.

- **Replay** plays back the recorded test run from its saved trace and masks. No VLM client is created, so it
  cannot call the API; the results are the ones reported above. It needs no API key, no Google Drive and no
  dataset download: the notebook reads `demo/demo_pack.npz` from this repository.
- **Live** runs the baseline and the agent again with Gemini. Every run starts with an empty cache, so every
  answer is new, and a session stops making calls after 0.30 USD. A live run can differ a little from the
  recorded one, because the VLM does not answer exactly the same way every time.
- The interface is started with `share=False`: no public link, only the account running the notebook can open it.
- The pack holds seven test tiles (the walkthrough tile 243, a clear gain, the worst failure and four tiles
  picked by simple rules) with the agent's trace and both masks from the test run. The notebook checks that
  these masks give the recorded IoU. Without Gradio, `Demo.show(tile, mode)` prints the same steps inside the
  notebook.

## Limitations

- The agent can only choose among NBR candidates; burned pixels that no candidate covers are lost (the oracle ceiling is 0.737 on validation and 0.748 on test).
- VLM answers vary between runs (about ±0.01 IoU on validation); one selection answer changes on some tiles when asked again.
- Fields and bare soil can measure like burn scars in NBR; both the VLM and the spectral check confuse them. The re-check rule (challenge any drop with burn-like NBR) is eager: on the test set most of its reversals were wrong by count, even though the few right ones recovered large scars.
- The note that labels are fire perimeters was added to the agent's prompts during development. The baseline prompt does not have it, and the baseline was not tested with it.
- Results depend on one commercial model and its pricing.
