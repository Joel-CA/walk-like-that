# Style-blend diagnostic results — 2026-10-29

Frozen epoch100 model; five reference pairs, nine weights, independent/forward/reverse modes. Four-second holds, first second excluded from summaries, one fixed noise seed per hold. No training or cluster jobs. This is post-hoc diagnosis, not a memorization test.

## At a 50/50 latent blend

Endpoint projection below is a geometric diagnostic of mean pose, not a perceptual percentage or classifier probability. A=0, B=1, computed from the independent generated endpoint poses.

| Reference pair | Independent Neutral history | Ascending A→B history | Descending B→A history | Forward/reverse mean-pose gap |
| --- | ---: | ---: | ---: | ---: |
| Aeroplane_Dinosaur_FW | 0.680 | 0.040 | 0.968 | 12.83 cm |
| Aeroplane_Dinosaur_SW | 0.242 | 0.118 | 0.961 | 11.43 cm |
| Aeroplane_Dinosaur_TR1 | 0.883 | 0.098 | 0.983 | 12.82 cm |
| Aeroplane_Zombie_FW | 0.129 | 0.106 | 0.123 | 0.27 cm |
| Dinosaur_Zombie_FW | 0.079 | 0.064 | 0.096 | 1.15 cm |

## Interpretation

The Aeroplane/Dinosaur tests show large directional differences at the same blend and matched diffusion noise. The FW 50/50 hold has wrist separation of 1.321 m ascending versus 0.325 m descending; independent Neutral history yields 0.601 m. This supports history dependence under the four-second-hold protocol. The independent response is also nonlinear, and thresholds depend on the selected reference clips. Aeroplane/Zombie is close to A at 50/50 in all three modes, illustrating that behavior is pair-specific.

These results do not establish memorization, a discontinuous mathematical mapping, or permanent attractors. Longer holds, additional seeds, more reference windows and different commands could change the result. Temporal standard deviations are gait variation, not uncertainty across trials. Endpoint projection summarizes time-averaged pose and does not capture all stylistic dynamics.

Next focused diagnostic: repeat the strongest direction-dependent weights with longer holds and several fixed noise seeds, then compare default past attention against one prespecified weaker-history setting. Keep the current frozen baseline and do not retrain based solely on these figures.

## Files and reproduction

Local gallery: `runs/style_blend_sweep_20261029/index.html`. That directory contains 15 GIFs, five plots, per-frame CSVs, raw rollout NPZs, a manifest of references/seeds/weights/checkpoint identity, and combined summary.csv. Full viewing/measurement definitions are in its README.md. Runtime artifacts are intentionally excluded from Git.

Generator: `python -m walk_like_that.evaluation.style_blend_sweep --checkpoint runs/carc/reproduction_all100_v1/demo/epoch100.pt --data data/100style.pkl --output runs/new_blend_sweep --device cpu`. Output directory must be new. See README.md for thread limits.
