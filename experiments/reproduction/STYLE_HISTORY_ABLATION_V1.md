# History-attention ablation — 2026-10-29

**Recommendation: retain baseline defaults. Weaker history attention removes much of the history dependence but is not a general solution for balanced style interpolation.** This is an inference-only diagnosis; no weights, demo defaults or frozen benchmark were changed.

## Paired protocol and validation

Fixed epoch100 model and 50/50 Aeroplane/Dinosaur SLERP; three centered reference pairs (FW/SW/TR1), three noise seeds (2026–2028), three starting histories, 20-second holds. Style attention remains +2. Compare past bias -1 (baseline), -2 and -3. The additive bias affects key columns for both past pose and difference tokens; more-negative is weaker, not a percentage of history retained.

Eight-second endpoint warmups always use baseline attention, with identical states cloned into all settings. Hold noise is matched. The 27 prior baseline holds were reused with file hashes checked; 54 new holds were generated. One baseline case was independently replayed with exactly zero feature difference. Exact reference/seed/checkpoint identities are in runs/style_history_ablation_20261029/manifest.json. No cluster jobs or training were run.

All 81 compared holds have finite features and unit latents; 243 window rows, 81 continuity rows and 81 gap rows are complete. Six animated GIFs decode through all 45 frames and three plots were generated. Eleven targeted tests passed. A continuity index issue was detected during analysis: rollout call starts include the warmup frame offset, while the returned features do not. Corrected the conversion to hold-local indices, added a shifted-timestamp regression test, and recomputed all continuity CSVs and plots from unchanged motions. The original generation source and corrected analysis source hashes are both retained in the manifest.

## Late history gap (seconds 17–20)

Mean per-joint distance between time-averaged heading-local poses from Aeroplane versus Dinosaur starting histories; ranges span three seeds, not confidence intervals. Values below 0.01 cm are rounded; no claim of absolute mathematical identity is needed.

| Reference pair | Baseline -1 | Weaker -2 | Weaker -3 |
| --- | ---: | ---: | ---: |
| FW | 12.54–12.89 cm | <0.01 cm | <0.01 cm |
| SW | 11.25–11.47 cm | <0.01–10.14 cm | <0.01 cm |
| TR1 | 12.73–13.19 cm | <0.01 cm | <0.01 cm |

The side-walking references remain seed/history-sensitive at -2. Bias -3 removes the measured late history gap in all nine reference/seed combinations. That does not establish successful perceptual interpolation: several histories can converge to the same endpoint-like pose.

## Endpoint resemblance at bias -3

Project the late mean pose onto the line between the baseline A/B warmup endpoint means. A=0, B=1. This geometric proxy is not a style probability or human perception score, and differs from the earlier short-sweep endpoint definition.

| Reference pair | Projection across all seeds/histories | Interpretation |
| --- | ---: | --- |
| FW | 0.952–0.977 | Near Dinosaur in this pose diagnostic |
| SW | 0.310–0.406 | Intermediate, leaning toward Aeroplane |
| TR1 | 0.882–0.906 | Nearer Dinosaur |

Thus the same nominal 50/50 latent mix yields reference-dependent postures. Reduced history dependence alone does not fix the nonlinear latent-to-motion response.

## Tracking and continuity tradeoffs

Equal averages over three reference pairs × three seeds × three starting histories:

| Measurement | Past -1 | Past -2 | Past -3 |
| --- | ---: | ---: | ---: |
| Late original-command position error | 1.09 cm | 1.93 cm | 2.33 cm |
| Root-relative acceleration RMS, full hold | 5.49 m/s² | 10.24 m/s² | 12.19 m/s² |
| Call-boundary joint-step p95, full hold | 2.64 cm | 3.06 cm | 3.26 cm |

Root-relative acceleration removes root translation but includes gait, pose transitions and rotation. Boundary steps are RMS over joints then p95 across call boundaries. Neither is a physical stability/contact score or proof that every increased movement is undesirable. The numerical increases motivate visual review; they do not justify an automatic quality judgment from acceleration alone. Per-case/seed/history metrics remain available rather than only aggregates.

## Interpretation and next step

The intervention supports past conditioning as a contributor to the observed history dependence. It does not establish training-set memorization, a universally smooth latent geometry, or a best inference setting. We should not silently replace the paper baseline or the demo default with -3.

Review the six early/late GIF grids first. Before a training-level change, the focused next diagnostic would be a full blend-weight curve under fixed noisy inputs and identical history (single denoising prediction), compared with autoregressive rollout curves. This separates nonlinear decoder response from recurrent history effects without changing training. Any candidate default must then preserve steering/continuity and transfer across additional style pairs and references; these results alone support no new default or retraining decision.

## Review artifacts

Gallery: runs/style_history_ablation_20261029/index.html. GIF rows are past biases -1/-2/-3, columns are Neutral/Aeroplane/Dinosaur starting histories; all GIFs use the prespecified seed 2026. The quantitative CSVs/plots include all three seeds. Early/late windows are seconds 1–4 and 17–20. Full protocol is in that directory's README.md; exact reused baseline files and hashes are in manifest.json; verification.json records the completed checks. Raw artifacts remain local, excluded from Git.

Generator: `python -m walk_like_that.evaluation.style_history_ablation --checkpoint runs/carc/reproduction_all100_v1/demo/epoch100.pt --data data/100style.pkl --baseline runs/style_blend_persistence_20261029 --output runs/new_history_ablation`. Output directory must be new; see README for environment/thread limits.
