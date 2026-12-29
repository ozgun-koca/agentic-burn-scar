# Demo pack

`demo_pack.npz` lets the demo (`notebooks/08_demo.ipynb`) replay the recorded test run without an API key, Google Drive or a dataset download.

It holds:

- seven test tiles of the [IBM–NASA HLS Burn Scars](https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars) dataset (six bands and the label mask each; dataset licence CC BY 4.0): 243, 75, 93, 54, 73, 27 and 87;
- the training-set histograms the agent uses (NBR thresholds, reference values, colour stretch);
- for each tile, the agent's trace and the masks of the agent and of the single-pass baseline from the one-time test run (`notebooks/06_test_set_evaluation.ipynb`).

`burnscar_agent.demo.load_pack` reads it and `check_pack` verifies it: the saved masks give the recorded IoU and the reviewed regions can be redrawn from the tiles. `build_pack` (section 2 of the demo notebook) rebuilds it from the test notebook's outputs.
