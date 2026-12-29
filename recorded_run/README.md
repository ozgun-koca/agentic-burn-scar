# Recorded run

The files of the one-time test run (`notebooks/06_test_set_evaluation.ipynb`), so that the results can be recomputed without an API key:

- `vlm_cache.zip`: every answer of the vision-language model, one JSON file per call (model, thinking level, prompt, answer, token counts). The cache key covers the model, the prompt and the image bytes, so running the same code on the same tiles reads these answers instead of calling the API.
- `test_outputs.zip`: the saved outputs of the test notebook (result tables, per-tile scores, the agent's traces, the predicted masks of every system) and the training-set statistics.

`notebooks/00_main_results.ipynb` unpacks both archives and runs the evaluation again from them.

Replay needs OpenCV 4, the version of the test run: the selection picture and the baseline's grid picture carry small text labels, and OpenCV 5 draws text differently, which changes the image bytes and therefore the cache key. The notebooks take care of this.

No API key and no personal data are in these files.
