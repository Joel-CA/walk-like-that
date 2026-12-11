# Joint epoch100 blending: fixed-input repeat and controlled history replay

**History feedback is a major contributor to the sharp response in these tests.** The final joint model responds more gradually to SLERP under fixed history, but develops endpoint-like behavior during autoregressive rollout. Changing history alone can change the next prediction substantially at an unchanged style latent. This supports a learned dependence on recent motion; it does not establish memorization, a hard style selector, or permanent attractors.

Gallery: `runs/joint_blend_debug_20261109/index.html`. Includes response curves, paired-history effects, velocity-correction controls and **12 GIFs**. Numerical summary: [joint_blend_debug_20261109.json](joint_blend_debug_20261109.json).

## Protocol and scope

Checkpoint: final joint epoch100, SHA256 `3aac342b6b27639a908da579bae40049e0c36d7f096a52297727c1e48d35ab47`. All diagnostics run locally on CPU, with fixed +2 style / −1 past attention and a 0.8 m/s forward command. Three Aeroplane/Dinosaur reference pairs (FW, SW, TR1), three seeds (2026–2028), four-second rollouts. Reference windows are centered 150-frame clips, matching the October29 diagnostics. The live viewer normally takes the first window and retains previously generated history; these tests therefore do **not** claim to reproduce the user's exact slider trajectory or switching weight.

1. Repeated the prior fixed-input decoder protocol unchanged: 21 weights, timesteps0/3/7, complete diffusion chains with fixed history/noise, and nine autoregressive rollout weights. The first committed chunk exactly matches the corresponding fixed-history sample in all81 comparisons.
2. Recorded sampler calls without modifying production rollout. Captured incoming local history, trajectory, latent, full CPU RNG states and raw prediction. Ran correction-on/off pairs with identical initial history and RNG.
3. At each complete call, crossed three nearby latents with five histories: the three actual histories generated at neighboring weights, a fixed initial Neutral history, and an advancing recorded Neutral history. Held the central call's trajectory and **entire diffusion RNG stream** fixed. Replayed predictions are not fed back into later motion.
4. Added an 80% check using histories from 55%, 80% and 85% rollouts, holding the 80% call's trajectory/noise fixed. This deliberately supplies an A-like history rather than only nearby histories that have already settled near Dinosaur.

The replay grid was adapted after the fixed-input repeat located the new switching region: 55/60/65%, 60/65/70%, and 75/80/85%. Initial partial work on 45/50/55% and75/80/85% is preserved under `runs/joint_history_replay_20261109_superseded_grid/` and excluded from final results. These are exploratory diagnostics, not held-out selection or paper benchmark scores.

## Fixed-input response versus rollout

Unlike the older checkpoint, the strongest switch is no longer centered at50%. Representative mean wrist spacings across three seeds:

| Reference pair | Dinosaur weights | Fixed-history full diffusion (m) | Later rollout, seconds1–4 (m) |
| --- | --- | --- | --- |
| FW | 55% → 60% | 0.733 → 0.637 | 1.296 → 0.501 |
| SW | 60% → 70% | 0.681 → 0.563 | 1.302 → 0.384 |
| TR1 | 60% → 65% | 0.725 → 0.636 | 1.345 → 0.493 |

The fixed-history and late-rollout averages have different horizons and phases; compare their response shapes, not reconstruction quality. The joint model has not eliminated the abrupt late response; its transition region moved. A literal claim that it always switches at80% would be unsupported.

## Controlled intervention: changing only history

At call6 (3.4s), hold latent, trajectory and random draws fixed; substitute histories from neighboring rollouts. These are absolute changes in mean predicted wrist spacing over20 future frames, averaged across three seeds:

| Case / central latent | Donor history weights | History-only change (cm) | Latent-only change with central actual history (cm) | Latent-only change with fixed Neutral history (cm) |
| --- | --- | ---: | ---: | ---: |
| FW / 60% | 55% versus65% | 92.68 | 4.39 | 21.25 |
| SW / 65% | 60% versus70% | 93.72 | 25.37 | 15.96 |
| TR1 / 65% | 60% versus70% | 93.74 | 7.94 | 23.83 |

The latent-only columns use the same lower/upper weights as the donor-history column, but keep the indicated history fixed. These are conditional contrasts, **not additive fractions of explained error**. History-only ranges across seeds are91.67–94.28cm,93.41–94.18cm and93.53–94.15cm respectively. Knee flexion changes by18.81°,23.60° and17.29°; forward lean changes by8.97°,10.02° and9.94°. The effect extends beyond arm spacing.

All histories start identically in the Neutral-initialized runs, so the paired history effect begins at zero. It grows as the generated histories diverge. The observations support feedback amplification and saturation around different motion patterns, without establishing globally stable attractors.

At **80% Dinosaur**, the additional broader-history replay gives:

| Reference pair | A-like history from55% rollout | Actual80% history | B-like history from85% rollout |
| --- | ---: | ---: | ---: |
| FW | 0.671m | 0.345m | 0.344m |
| SW | 0.819m | 0.352m | 0.351m |
| TR1 | 0.876m | 0.361m | 0.359m |

Thus even a strong Dinosaur latent can produce a different next chunk when the preceding motion is A-like. This is a one-call intervention, not a new long-hold hysteresis measurement on the final checkpoint.

## Other explanations checked

- **Velocity correction:** disabling it leaves the sharp wrist-response curves largely unchanged. The largest paired difference in late mean wrist spacing is1.61cm across all tested seed/weight/reference combinations. This does not support correction as the main cause here.
- **Noise mismatch:** 189 original-history replays match their captured raw predictions exactly; another9 exact controls pass in the broad-history experiment. Every paired replay preserves the caller RNG and verifies identical diffusion draw consumption.
- **Coordinate/overlap bookkeeping:** reconstructed committed features match exactly across1008 calls. Maximum heading-frame round-trip error is `3.58e-7`; conditioned-trajectory mismatch is zero; overlap changes no frame outside its intended region. Its maximum direct change in a20-frame mean wrist measurement is1.50cm. These checks find no bookkeeping error; they do not causally eliminate all accumulated effects of legitimate overlap blending.
- **Instrumentation:** 27 independently regenerated full rollouts match the uninstrumented decoder diagnostic exactly.
- **Latent traversal:** all saved latents are finite and unit length. Fixed-history predictions still respond to intermediate latents. These results do not indicate a discrete label-selection mechanism.

## Recommended next steps

Preserve the final checkpoint and the demo defaults. More unchanged training is not supported by this evidence as the first remedy.

1. Separate **pose-history** and **motion-difference** influence with paired interventions. The current history substitution changes both because differences are computed from the supplied history. Establish whether static posture carryover, motion dynamics, or their interaction causes the saturation before changing conditioning.
2. Recheck the effective training history masking and loss contributions against the frozen paper adaptation. A correct15% mask probability alone does not guarantee the same reliance on history as the paper's model.
3. If a targeted intervention improves blending, evaluate it as a separate ablation with steering, continuity and foot-motion checks across additional style pairs. The earlier uniform reduction of past attention degraded tracking/continuity proxies, so simply weakening all history is not an established fix.

The evidence favors a learned conditioning/rollout issue over an implementation error in SLERP, random-state pairing, or world-frame bookkeeping. It does not locate a unique training defect or establish why the authors' model performs better. Latent disentanglement and training-set nearest-neighbor tests remain separate questions.

## Artifacts, validation and reproduction

- Fixed-input repeat:918 metric rows,81 initial-chunk checks,126 NPZ archives, three GIFs.
- Controlled replay:126 traced rollouts,1008 call checks,2835 crossed predictions,189 exact replay controls,315 NPZ archives, nine GIFs.
- Broader80% replay:81 predictions, nine exact controls, nine NPZ archives.
- All450 NPZ archives have finite numerical arrays; saved latents are unit length. All12 GIFs decode through60 frames each; gallery links resolve. **14 focused tests passed**, including moving-frame/overlap reconstruction, transparent tracing and history-only replay with RNG preservation.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/walk-mpl PYTHONPATH=.
.envs/walk-like-that/bin/python -m walk_like_that.evaluation.style_decoder_probe \
  --checkpoint runs/joint_final_20261109/checkpoints/epoch_0100.pt \
  --data data/100style.pkl --output runs/new_joint_decoder_probe
.envs/walk-like-that/bin/python -m walk_like_that.evaluation.style_history_replay \
  --checkpoint runs/joint_final_20261109/checkpoints/epoch_0100.pt \
  --data data/100style.pkl --output runs/new_joint_history_replay
.envs/walk-like-that/bin/python scripts/diagnostics/joint_blend_report.py \
  --decoder runs/new_joint_decoder_probe --replay runs/new_joint_history_replay \
  --checkpoint runs/joint_final_20261109/checkpoints/epoch_0100.pt \
  --output runs/new_joint_blend_report
```

The report also reads the preserved October29 decoder CSV for the older-model overlay. No new training, cluster job, baseline inference change, or physics-policy experiment was performed.
