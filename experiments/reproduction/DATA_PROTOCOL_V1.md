# Diffusion data/training protocol v1

Frozen 2026-10-23 for the documented `camdm_adapted_v1` baseline. These splits and unreported hyperparameters are implementation choices, not recovered author identities. The classifier review does not select the unseen styles.

## Partitions

Reuse the existing whole-clip classifier partitions to reserve **one development and one final test clip per style**. The generator's reference/content training windows come only from the remaining clips. This additional clip separation is a documented departure from an unspecified author clip split; epoch counts therefore do not imply equal data exposure to the paper.

| Protocol | Training styles / clips | Development styles / clips | Final test styles / clips | Windows/epoch | Updates/epoch | Updates/100 epochs |
| --- | --- | --- | --- | ---: | ---: | ---: |
| all100 | 100 / 610 | 100 / 100 | 100 / 100 | 300,053 | 9,377 | 937,700 |
| unseen90_10 | 90 / 550 | 90 / 90 | 100 / 100 | 270,136 | 8,442 | 844,200 |

The 90/10 holdouts are **Angry, Balance, BentForward, Flapping, LookUp, Morris, Penguin, RaisedRightArm, SlideFeet, Superman**. Rank style names by SHA-256 of `wlt-unseen-v1:20261023:STYLE` and take the first ten, excluding Aeroplane/Dinosaur because they were prior development cases. The ranked set is independent of classifier accuracy and historical generation scores. Historical models have seen most of these styles; this is a fresh-model unseen-style test, not a claim that researchers have never inspected their data.

Unseen styles appear in neither training nor epoch development/previews. At final inference their example references come from the reserved reference pool (the classifier's training clips); none of those clips are generator training inputs in the 90/10 protocol. Final real-feature clips are separate from all example references. The classifier still recognizes all 100 styles, including generator holdouts, as required for evaluation. Report seen and unseen groups separately.

Manifests: `diffusion_{all100,unseen90_10}_{local,carc}.json`. Location variants differ only in the exact source-pickle checksum. They record canonical clip names, full numerical/preprocessing and skeleton identities, window counts, sampling probabilities, full config and update budget. They override the historical pickle's 98/2 `train_motions` partition. Dataset/config/manifest changes fail validation or checkpoint resume.

## Sampling, training and development

- Full architecture and objective: [candidate_v1.yaml](candidate_v1.yaml), [OBJECTIVE_V1.md](OBJECTIVE_V1.md).
- Fresh seed 42; 100 epochs, Adam 1e-4, batch 32, gradient norm clipping at 1. No optimizer reset, learning-rate schedule, mixed precision or test-based early stopping.
- Every stride-5 content window is visited once per epoch in a shuffled order; last batch is retained. Clip probability is proportional to its count of valid content windows, explicitly recorded in each manifest. Style sampling is not balanced.
- Reference length is uniform over integer 30–150 frames; draw a start in the same training clip, preferring nonoverlap with the content. These sampling details are implementation assumptions.
- Every epoch: fixed-seed development probes at diffusion timesteps 0 and 7, using seeds 101/202, one held-out clip per training style. Reference is its first 150 frames; target follows it. No held-out-style targets contribute to these probes.
- Every epoch: three-second fixed previews for Neutral, Zombie, Aeroplane and Dinosaur, drawn only from development clips. Neither previews nor development MSE select the final weights. W&B receives the metrics and GIFs.
- Select the **fixed final epoch 100**. If training fails, preserve the failed run and record the repair as a new protocol if it changes the method. Additional seeds are independent fresh starts, not continuation RNG changes.

cluster's GPU partition has a 48-hour maximum. The initial all100 run is split into **two dependent 50-epoch invocations**, each with a 48-hour ceiling, one V100, four CPUs, 32 GB. The second resumes the same optimizer/model/RNG/W&B run; the frozen total remains 100 epochs. A regression test establishes identical CPU results for uninterrupted versus complete-epoch chunked training. A partial-epoch diagnostic checkpoint cannot initialize the reproduction baseline. Resume from a different data protocol is rejected.

```bash
walk-like-that train --data data/100style.pkl \
  --config experiments/reproduction/candidate_v1.yaml \
  --data-manifest experiments/reproduction/diffusion_all100_local.json \
  --output runs/reproduction/all100 --device cuda --epochs-per-invocation 50 \
  --preview-every 1 --preview-styles Neutral Zombie Aeroplane Dinosaur --wandb
# Second invocation: same arguments plus --resume runs/reproduction/all100/latest.pt
```

cluster runner: `scripts/slurm/reproduction_baseline.slurm`; source, manifest and dataset verification plus the full test suite precede training. The first all100 baseline is launched before the separate 90/10 run and additional seeds. Those later protocols are already specified; no unseen evaluation is used to tune this first baseline.
