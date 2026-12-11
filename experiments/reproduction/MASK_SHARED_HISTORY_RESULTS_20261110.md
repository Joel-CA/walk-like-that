# Shared-history masking diagnostic: results

**The30% pilot does not show a broad, consistent increase in style sensitivity at fixed inputs. History-dependent saturation remains in all five checkpoints.** There is a small consistent gain when the supplied history is Dinosaur-like, but mixed effects for Neutral and Aeroplane-like histories. Thus the evidence does not support a simple account in which additional masking generally repaired conditioning and autoregressive feedback alone hid the improvement. Keep the parent and15% baseline; do not extend or promote these pilots.

## Experiment and integrity

Followed the [declared protocol](MASK_SHARED_HISTORY_PROTOCOL_20261110.md): five checkpoints, three Aeroplane/Dinosaur reference pairs (FW,SW,TR1), three noise seeds, seven latent weights. Every checkpoint receives the same raw references, captured parent history, trajectory and full diffusion random stream. Each model uses its own style encoder, so identical numeric latents across checkpoints are neither assumed nor required. Training masking is inactive during evaluation.

- **945 fixed-history diffusion predictions**, **315 new autoregressive rollouts**,1,260 measurement rows.
- Nine original parent-call replays reproduce captured predictions exactly. Shared-history/trajectory/RNG arrays match bit-for-bit across all five checkpoints; replay preserves caller RNG and checks identical draw consumption.
- All five checkpoint hashes match the preceding pilot comparison.180 saved NPZ archives hash-check and contain finite arrays; all three GIFs decode through30frames. Unit latent checks pass. Six focused history-replay/component/attention tests pass.
- Source, data, checkpoint and trace hashes recorded in the local manifest. No cluster allocation, training update, checkpoint promotion or inference-default change.

The frozen caller is the parent's60% rollout call6 at3.4s. Histories are initial Neutral, parent55% and parent85% at that call. Replay predicts20frames; independent4-second rollouts are summarized over their final60frames. Compare response shapes; do not treat these unequal horizons as a direct reconstruction-error comparison.

## What changed at fixed inputs?

Measure the mean heading-local joint-trajectory displacement produced by changing Dinosaur weight50→70%, holding all other inputs fixed. Positive percentages mean greater sensitivity, **not necessarily better motion or smoother interpolation**. Values below are30% masking relative to the matched15% continuation, averaging three noise seeds within each reference case.

| Continuation seed | Reference | Neutral history | Parent55% history | Parent85% history |
|---|---|---:|---:|---:|
|4021|FW|+6.6%|−39.9%|+13.3%|
|4021|SW|−18.4%|+4.1%|+9.1%|
|4021|TR1|−7.2%|+29.9%|+1.1%|
|4022|FW|+4.3%|−3.0%|+31.1%|
|4022|SW|+24.1%|−2.6%|+12.3%|
|4022|TR1|+8.9%|−6.7%|+17.1%|

The consistent parent85% gain is small in absolute terms: treatment response remains approximately1.04–1.46cm across the six case/seed means; its paired increase is approximately0.02–0.31cm. It does not approach the broad mid-blend response seen with Neutral history. Neutral-history treatment responses are4.51–5.80cm; parent55%-history responses are1.45–3.65cm. Encoder and decoder changes are combined in this end-to-end contrast.

## History still shifts the effective response substantially

At a fixed60% latent, exchanging parent55% for parent85% history changes predicted heading-local joint trajectories by approximately**13.6–16.8cm** (case/continuation-seed means across the15%/30% pilots). This holds latent, command trajectory and diffusion noise constant. It is a causal history intervention, but donor histories can be atypical for the continuation model and may carry phase/dynamic differences as well as pose. It is not a decomposition into independent causes of error.

The figure makes this visible:

1. **Initial Neutral:** all models respond comparatively gradually across the sampled middle weights.
2. **Parent55% history:** the curve stays near its low endpoint through much of the middle range; a large remaining change occurs above70%.
3. **Parent85% history:** the curve is already near its high endpoint by50%; middle-weight sensitivity is small.
4. **Autoregressive rollout:** every checkpoint again shows a steep switch in the sampled middle range. Small continuation-dependent shifts remain; no broad smoothing emerges across FW,SW,TR1.

The fixed-history curves outside50–70% are sparsely sampled: lines connecting0→50% and70→100% do **not** establish smooth interpolation inside those intervals. Mean-pose projection also hides phase and changes orthogonal to the endpoint axis. Full predicted features and whole-joint trajectories are preserved for follow-up. This test neither proves memorization nor identifies a unique paper-implementation defect.

## Decision and next useful check

The earlier pilot no-go is unchanged. More unchanged30% continuation is not supported. This comparison narrows the interpretation: there is **history-dependent conditional saturation already within a single prediction**, with additional abruptness during autoregression; the intervention did not consistently remove that saturation.

The next bounded diagnostic should resolve the poorly sampled conditional thresholds: use a predeclared denser weight grid spanning40–90% with shared Neutral/55%/85% histories and independently initialized rollouts, retaining all continuation seeds and these three reference windows. Measure transition location and width, rather than equating greater response with smoother response. Check endpoint preservation and whole-joint curves. This uses existing checkpoints and needs no training. It can distinguish shifted thresholds from wider interpolation regions before proposing a new objective or conditioning change.

Any subsequent blend-consistency or history/style-conflict training objective would be a separately named research extension, not a silent paper-baseline correction. Do not choose a long training run from these diagnostic clips alone.

## Review artifacts

- Gallery: `runs/history_mask_pilot_v1_20261110/shared_history/index.html`.
- Figure: `shared_history/curves.png`: rows are the three shared-history modes then autoregression; columns FW,SW,TR1; curves average three noise seeds.
- GIFs: `shared_history/FW.gif`, `SW.gif`, `TR1.gif`. Rows parent,4021/15%,4021/30%,4022/15%,4022/30%; columns50%,60%,70% Dinosaur; final2seconds, noise seed2026. GIF decoding and a representative FW frame were inspected; this is not a comprehensive visual-quality certification.
- [Compact results/provenance](mask_shared_history_results_20261110.json).
- Runners: `scripts/diagnostics/mask_shared_history_probe.py` and `scripts/diagnostics/mask_shared_history_report.py`. Run from repository root with `PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/walk-mpl` and `.envs/walk-like-that/bin/python`. Probe refuses an existing output directory. The report regenerates the gallery and paired contrasts from completed artifacts.
