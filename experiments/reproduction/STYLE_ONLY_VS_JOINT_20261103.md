# 100STYLE-only versus joint training — 2026-11-03

Matched checkpoint comparison requested by the user. Review: `runs/style_only_vs_joint_20261103/index.html`. The 100STYLE-only baseline is epoch100 (937,700 updates); joint training is epoch34 (637,636 updates). Configuration, skeleton and empty holdout-style lists match, but training duration, dataset exposure and mixture differ. This is not a compute-matched or multi-seed dataset ablation.

Baseline SHA256: `9622fa9d384afa8fed817fcc1db06e24816be6b001b346759fc034230cdce245`. Joint SHA256: `aa4ea586e4e04f3baa93c6b39940a44df7b5b91c3e709d39198fe21252a38f15`.

## Identical development evaluation

Both checkpoints were evaluated locally on the exact same frozen 100STYLE development clips and 100 AMASS development probes (five collections), including identical reference/content windows, seeds and timesteps. AMASS files were fetched from the NFS training inputs and checked against the frozen manifest. The rerun joint metrics reproduce its recorded epoch34 values to floating-point precision.

| Denoising MSE, lower is better | 100STYLE-only epoch100 | Joint epoch34 |
| --- | ---: | ---: |
| 100STYLE development | 0.00260605 | 0.00317631 |
| AMASS development | 0.02278474 | 0.00469015 |

Joint training reduces AMASS error by **79.4%** (about **4.86× lower**), while its 100STYLE error is **21.9% higher**. Every evaluated AMASS collection improves substantially. This supports better reconstruction of held-out AMASS motions, not a claim about unseen semantic styles, free-rollout quality or physical tracking. The 100STYLE difference should not be attributed solely to adding AMASS: joint training has had only 34 passes over the 100STYLE training clips versus 100 for the baseline.

## Matched rollouts

Reused all seven references, both starting-history conditions, fixed seed 20261103 and 0.8 m/s forward command from the previous review. Generated fourteen eight-second baseline rollouts and compared them with the existing joint epoch20/34 outputs. GIFs display seconds 4–8 alongside the reference; reference phases are not synchronized target poses.

- **Seen styles:** both express recognizable posture differences; selected posture averages sometimes favor joint34 even though aggregate denoising error favors the baseline. These are different measurements, not contradictory results.
- **Novel HumanEva references:** the baseline has almost identical wrist spacing (~0.31 m) across Box, Jog and Gestures. Joint34 differentiates them much more (0.45 / 0.49 / 1.02 m), closer to reference spacing (0.52 / 0.50 / 0.96 m). Torso lean also moves toward those references. These examples support stronger use of unfamiliar upper-body reference configurations, but do not prove unseen-style generalization across a benchmark. The slow fixed command constrains interpreting jogging dynamics.
- **Chicken:** improvement is mixed, not a clear overall win.

| Chicken posture, common history | Reference | 100STYLE-only epoch100 | Joint epoch34 |
| --- | ---: | ---: | ---: |
| Wrist spacing, m | 0.573 | 0.341 | 0.564 |
| Forward torso lean, degrees | 27.16 | 27.41 | 15.36 |
| Knee flexion, degrees | 55.11 | 41.42 | 42.80 |

Joint34 captures wrist spacing much better, but the baseline matches forward lean much better. Both are less crouched than the reference. Do not turn the AMASS denoising improvement into an unsupported claim that every custom style transfers better.

## Reproduction and limits

Script: `scripts/diagnostics/style_only_vs_joint.py`. Inputs include the existing progress-preview references and trajectories, copied fixed AMASS probes and frozen protocol. Outputs include six GIFs, full baseline rollouts, CSV posture/control/FK measurements, full per-clip denoising reports and manifest. No training/campaign settings changed, no new cluster jobs launched, no final-test tuning or checkpoint selection performed.

A fair later dataset-effect study should compare completed schedules and/or matched compute, multiple seeds and a larger frozen custom-reference set. These previews are useful diagnostics, not that study.
