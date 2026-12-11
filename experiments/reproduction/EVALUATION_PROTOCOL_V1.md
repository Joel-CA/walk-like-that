# Frozen kinematic evaluation schedule v1

This schedule follows the supplied paper's Appendix A.3 sample counts and metrics, with explicitly declared choices for unspecified details. Machine-readable schedule: [evaluation_schedule_v1.json](evaluation_schedule_v1.json). It is shared across the two diffusion protocols and future variants; classifier identity, reference clips, frame ranges, commands, seeds and inference settings are fixed before new full training.

- **Single style:** one continuous 1,200-second rollout for each of 100 styles, 30 FPS (36,000 frames/style). Full twenty-minute continuity is retained. Initial history is a fixed Neutral reference-pool window; style reference is a fixed 150-frame window from that style's reference pool. No final test clip is used as an input reference.
- **Transitions:** every ordered distinct pair, five repetitions: **49,500 ten-second clips**. Generate five seconds with source style, then five with destination style. Force a diffusion call at frame 150 so the reference switch occurs at exactly five seconds; overlap blending remains enabled. Initial history is the same fixed Neutral window. References cycle through the fixed per-style reference pool across repetitions.
- **Commands:** NumPy PCG64, piecewise constant every two seconds; independently uniform forward velocity [0,1.2] m/s, lateral velocity [-0.3,0.3] m/s, yaw rate [-0.6,0.6] rad/s, in heading-local coordinates. The paper specifies random commands but not these ranges/cadence. Single-style cases share one command stream; transition pairs share five streams. Model RNG seeds are fixed per case and paired across methods.
- **Inference:** (+2,-1) attention bias, velocity correction enabled, model's frozen eight diffusion steps and three-frame overlap. No tuning using final results.
- **Classifier:** frozen epoch-16 checkpoint and acceptance receipt. Its [known weaknesses](CLASSIFIER_RESULTS.md) apply to accuracy, FID and transition metrics. All 100 styles remain in reports.
- **FID/accuracy:** eight-frame windows (round(0.25×30)), normalized to their first-frame heading. FID is per style against the frozen classifier test clips. Macro-average all styles; report seen/unseen groups for 90/10. The helper evaluator can evaluate subsets, so only complete scheduled coverage qualifies as a final report.
- **Trajectory:** report `conditioned/` (latest-call unblended conditions), `command_trajectory/` (original commands), and legacy bounded feedback deviations separately. They answer different questions; imposed-condition errors are closest to the paper's description. Every NPZ includes full per-call anchors and local conditions.
- **Sliding:** report explicit ankle-centre proxy and coverage; absent contacts are undefined. Validated heel geometry remains unresolved, so these are not claimed as the paper's heel-sliding scores.
- **Transition success:** classify complete, nonoverlapping eight-frame windows starting at the exact switch. Success means any post-switch window predicts the destination; there is no additional deadline within the five-second observation. Report first successful observation time and post-switch window accuracy too. The 0.267-second discretization and short-window classifier are explicit assumptions. Missing clips are incomplete coverage, not counted as failures or silently omitted.

## Execution

The runner requires a final fixed-epoch checkpoint with matching data protocol, frozen schedule and classifier receipt. It executes an explicitly sized shard, refuses case overwrites and records checkpoint/protocol/output hashes. Separate single-style and transition output directories prevent mixed-style clips from entering single-style FID.

```bash
python -m walk_like_that.evaluation.reproduction_generate \
  --checkpoint /path/to/final.pt --data data/100style.pkl \
  --data-manifest experiments/reproduction/diffusion_all100_carc.json \
  --schedule experiments/reproduction/evaluation_schedule_v1.json \
  --classifier runs/carc/classifier_validation/classifier.pt \
  --classifier-acceptance experiments/reproduction/classifier_frozen_v1.json \
  --output runs/reproduction/final_evaluation --kind single --start 0 --count 1 --device cuda
```

Use the data manifest saved with the checkpoint (cluster in this example); the acceptance receipt verifies the equivalent local dataset. `--kind transition` uses the ordered transition schedule. `summarize_transitions(directory, schedule_path)` verifies identities/hashes and recomputes scores, returning a macro success rate only when all 49,500 cases are present. Single-style metrics use the existing evaluator with `--require-validated-classifier --classifier-acceptance ...` on the `single/` directory. Full generation is deferred until final baseline weights exist; no paper-scale result has yet been produced.
