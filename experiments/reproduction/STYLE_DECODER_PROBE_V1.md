# Fixed-input style decoder probe — 2026-10-29

**Result: the sharp blend response develops predominantly during autoregressive rollout in these cases. Retain the frozen checkpoint and current demo defaults.** Single denoiser calls and complete fixed-history diffusion samples respond more gradually to the latent blend than the later rollout. This is not evidence establishing training-set memorization.

## Protocol

Frozen epoch100 checkpoint SHA256 `9622fa9d384afa8fed817fcc1db06e24816be6b001b346759fc034230cdce245`, baseline style +2 / past -1 attention, Aeroplane/Dinosaur FW, SW and TR1 reference pairs, seeds 2026–2028, fixed Neutral initial history and 0.8 m/s forward command. No training or cluster jobs; no model or demo-default changes.

1. Single denoiser: 21 SLERP weights at 0.05 increments, timesteps 0/3/7. Exact noisy input, history, timestep and command held fixed while the latent changes; input hashes checked after each prediction. Noise is added to one recorded Neutral future. At t0 the input already conveys substantial Neutral motion, so this is a sensitivity probe, not a reconstruction-quality comparison.
2. Complete diffusion chain: 21 weights, identical initial pure noise and posterior RNG stream, fixed history and command, 20 output frames. Iterative denoising is allowed, without feeding generated motion back as history.
3. Autoregressive rollout: nine weights (0, .25, .4, .45, .5, .55, .6, .75, 1), four seconds each. Compare first 17 committed frames and seconds 1–4. The first chunk exactly matches the fixed-history sampler after identical coordinate/rotation conversion.

The single-call and chain statistics average 20 frames, whereas the late rollout averages 90 frames. Gait phase and horizon differ. Later rollout includes history feedback, overlapping predictions, moving coordinates and velocity correction; this comparison does not isolate history alone.

## Quantitative response near the midpoint

Absolute wrist-separation change from 45% to 55% Dinosaur, in cm. Cells show mean over three seeds (minimum–maximum). This interval was examined because it spans the visible switching region; full response curves and five raw posture metrics are retained in `summary.csv`.

| Reference pair | Single denoiser, t7 | Complete diffusion chain | Later rollout, seconds 1–4 |
| --- | ---: | ---: | ---: |
| FW | 13.14 (12.81–13.79) | 5.42 (5.02–5.97) | 68.06 (62.13–74.04) |
| SW | 10.84 (10.64–11.21) | 9.22 (8.63–10.33) | 72.26 (66.53–77.43) |
| TR1 | 10.27 (10.03–10.65) | 9.90 (8.38–11.52) | 86.40 (83.11–89.94) |

Across all nine reference/seed combinations, later motion shows a substantially sharper wrist response over this interval. Knee flexion, pelvis height and torso lean also show sharper later-rollout curves in the plotted seed averages. These are posture measurements, not semantic style percentages. Intermediate latent weights need not yield linear posture changes.

Together with the preceding persistence and history-attention experiments, this supports a contribution from repeated generated-motion conditioning. It does not demonstrate a hard style selector inside the denoiser, global latent smoothness, permanent attractors, physical stability, or absence/presence of memorization. Only one style pair, three references and one navigation command were probed.

## Verification and review artifacts

- Completed 918 metric rows, 81 starting-chunk comparisons, 126 finite NPZ archives, three GIFs and three response-curve plots. Every starting-chunk maximum feature difference is exactly zero. Source hash matches the generation manifest; latent norms and animated GIF decoding verified.
- Twelve targeted tests pass: `tests/test_style_blend_sweep.py`, `tests/test_interactive.py`, `tests/test_attention_inference.py`.
- An initial raw-feature comparison failed because rollout sanitizes rotations and converts coordinates. Corrected the comparison to apply the same transform to the sampler output, then reran the experiment. The failed attempt remains separate under `runs/style_decoder_probe_20261029_failed_alignment/`; it is not interpreted as a model failure.
- Local gallery: `runs/style_decoder_probe_20261029/index.html`. Each reference folder has `response_curves.png` and `rollout_grid.gif`. GIFs use prespecified seed 2026 and show nine blend weights; plots use all three seeds, with min/max ribbons rather than confidence intervals. Inputs, predictions, full rollouts, manifest, CSVs and verification are retained locally and excluded from Git.

Generator: `python -m walk_like_that.evaluation.style_decoder_probe --checkpoint runs/carc/reproduction_all100_v1/demo/epoch100.pt --data data/100style.pkl --output runs/new_style_decoder_probe`. Use the project environment with bounded BLAS threads as shown in README.md; output must be new.

## Recommended next check

Before retraining or changing defaults, instrument successive rollout calls near the switching region (45/50/55% Dinosaur). Save each incoming history and predicted chunk, then replay identical noisy inputs/commands/latents with paired histories: the actual generated history versus a fixed or recorded-history control in the same local frame. Track when wrist span and knee flexion diverge and verify coordinate, overlap and correction paths. This can distinguish history-feedback amplification from other rollout operations more directly. Fixed-history replay is a diagnostic intervention, not a proposed live-demo behavior.

If that confirms feedback sensitivity, evaluate an explicitly separate experimental history-conditioning strategy with steering and continuity checks across additional style pairs. The earlier past-attention ablation worsened tracking/continuity proxies, so simply weakening history is not yet a justified fix. No retraining decision follows from this probe alone.
