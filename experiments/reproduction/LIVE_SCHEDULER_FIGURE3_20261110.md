# Live scheduler correction and published-style-pair previews

## Implemented

Added `inference/streaming.py` and connected the viewer to it. The generator predicts20frames, commits one displayed frame at a time, and normally samples again after17frames, preserving3overlap frames. A velocity-command change can trigger earlier once10frames have been committed. Commands received earlier affect the desired trajectory immediately, while generation waits for that minimum interval. Commands are causal: the scheduler does not know future keyboard events.

Only displayed frames advance world history, the velocity controller and frame offset. When early generation occurs, the next three unshown predictions supply the overlap, and the remaining unshown prediction is replaced. This avoids advancing controller/history to the end of a queued chunk and then silently skipping undisplayed motion.

**Explicit implementation choice:** style-only changes apply at the next nominal17-frame boundary; a velocity-triggered early call also uses the latest requested style. The paper does not specify a style-only slider timing rule. This choice preserves nominal generation during interpolation. Pause and reset retain their user-facing behavior. No model, training objective, latent interpolation or offline benchmark logic was changed.

## Validation

- Full test suite: **494 passed,3 skipped**. Three expected synthetic-training contact warnings were emitted.
- Streaming regression tests cover exact constant-command agreement with offline features/RNG/state, early command changes, state containing only displayed frames, retained overlap, transient commands reverted before the minimum interval, style-only scheduling and reset.
- Actual parent checkpoint: **10 exact120-frame streaming/offline comparisons** across both style pairs and all five blend weights at seed2026.
- Real UI draw callback tested headlessly with the actual parent: velocity changes at displayed frame5 yield call starts0,10,27; a style change at frame15 takes effect at call27. Pause leaves frame offset unchanged; reset restarts at0. This is an Agg-backend smoke test, not a manual window-interaction test.
- The headless smoke harness emitted a Matplotlib destructor warning during interpreter shutdown after assertions passed; no production exception occurred during generation or interaction callbacks.
- All38 preview NPZs contain finite arrays; hashes recorded. Four GIFs decode completely. Representative comparison frames inspected. `git diff --check` passes.

For constant commands, generation starts0,17,34,51,68,85,102,119 over120frames. The unchanged old audit helper `interpolation_cadence_check.py` reproduces the historical ten-frame wrapper for comparison; it no longer represents the current viewer implementation.

## Preview protocol

Parent joint epoch100, SHA256 `3aac342b6b27639a908da579bae40049e0c36d7f096a52297727c1e48d35ab47`. No pilots selected or promoted. Pairs: **Aeroplane/Dinosaur** and **Aeroplane/FlickLegs**. Centered150-frame FW reference windows, exact filenames/start indices in manifest. Initial history: centered10-frame Neutral FW clip. Constant0.8m/s forward command, attention+2/−1, noise seeds2026–2028.

Each independent clip resets Neutral history and RNG and holds B weight0,.25,.5,.75,1 for4seconds. Continuous playback holds each weight for4seconds along0→.25→.5→.75→1→.75→.5→.25→0 without resetting history or RNG. Actual latent changes occur at the next nominal sampler call and are recorded per frame; requested and active weights are distinct. The resulting delay is at most16frames. The GIFs show the final2seconds of each hold for seed2026, with all three seeds saved numerically.

Rows: independent starts, ascending continuous history, descending continuous history. Columns are arranged by increasing B weight even for the descending row; that row's playback order is right-to-left. The100% turning point is shared between the two directional rows, not a separately rerun descending episode. Separate reference GIFs show the actual5-second conditioning clips.

This is a declared approximation to the paper's qualitative examples, **not** recovered author settings or proof of paper-equivalent performance. No physics policy is present.

## Observations

At50%B, means over the final2seconds and three seeds:

| Pair / playback | Wrist separation m | Knee flexion degrees | Forward torso lean degrees |
|---|---:|---:|---:|
| Aeroplane/Dinosaur, independent |1.341|29.907|12.307|
| Aeroplane/Dinosaur, ascending |1.337|30.882|12.069|
| Aeroplane/Dinosaur, descending |0.678|47.646|19.291|
| Aeroplane/FlickLegs, independent |1.172|26.847|7.790|
| Aeroplane/FlickLegs, ascending |1.182|26.965|7.824|
| Aeroplane/FlickLegs, descending |1.172|26.896|7.646|

Aeroplane/FlickLegs shows intermediate poses and relatively consistent midpoint posture across these modes. Aeroplane/Dinosaur remains substantially path-dependent. These directional comparisons include differences in elapsed time, gait phase, RNG consumption and histories; they are descriptive, not a fresh isolated history intervention. The earlier paired replay experiments provide the controlled history evidence. Neither a few posture scalars nor selected GIF frames establishes full gait quality.

The live scheduling fix is a correctness improvement, **not a claimed cure for the trained model's blending response**. Constant-command equivalence with offline output means the existing offline failure remains relevant.

## Review and next direction

Open `runs/figure3_style_preview_20261110/index.html`. Two comparison GIFs and two reference GIFs are linked there. Numerical features, active/requested weights, call starts,84 measurement rows and provenance are saved alongside it. Compact evidence: [live_scheduler_figure3_20261110.json](live_scheduler_figure3_20261110.json).

Use the corrected demo with the parent explicitly selected:

```bash
bash scripts/live_demo.sh --checkpoint runs/joint_final_20261109/checkpoints/epoch_0100.pt \
  --style Aeroplane --style-b FlickLegs --blend 0.5
```

Swap `FlickLegs` for `Dinosaur` to inspect the harder pair. Styles use the viewer's cached first reference windows by default; the gallery uses centered windows, so exact visual agreement is not promised.

Retain the baseline and document pair-dependent interpolation as a limitation. Do not extend the failed masking pilots. Before new training, review these reference/continuous-history previews against the available author demonstration. Any targeted history/style-conflict or interpolation-supervision objective must remain a separately versioned research extension; no such experiment was launched here.
