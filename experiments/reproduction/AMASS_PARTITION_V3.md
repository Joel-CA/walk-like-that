# AMASS partition v3 — authorized comparison run

The user instructed us to leave exploratory job **13635063** running and launch a new job. Replacement GPU job **13641217** was submitted from the same verified, read-only snapshot; initial state is PENDING (Priority). Original job **13635486** failed before training on a cluster filesystem read (Errno 108, transport endpoint shutdown). All 73 snapshot hashes were reverified before retry; no output directory existed. The agent loop remains stopped/HUMAN, with no automatic continuation authorized.

## Frozen inputs and protocol

- Existing 100STYLE all100 cluster manifest and candidate-v1 configuration are unchanged.
- AMASS cache: `$CLUSTER_SCRATCH/amass/canonical_j23_v2_20261031`. Its existing manifest is preserved, not rewritten.
- AMASS partition identity: `5996048c4cb735d8393279a469877f70b9381f35bf4ee08f98d68e2fbd85614b` (canonical JSON hash).
- **10,682 train / 818 development clips**, grouped by source folders using the deterministic hash-ranked proposal in the gap review. This is not a claim of verified biological-person independence across collections.
- Five collections contribute up to 20 deterministic development probes each, **100 clips total**. Other held-out clips stay excluded from training. Single-folder Transitions remains training-only; HDM05 reserves one of four folders. No AMASS final-test result is claimed.
- The exact one-frame KIT file is an explicit exclusion, with source SHA verified on cluster before freezing the partition. Any other unresolved conversion errors are rejected. No blanket error acceptance is used by this training path.
- Balanced epoch sampling and stride 10 are preserved. Partition identity is stored in checkpoint/W&B metadata, and the full protocol is saved beside outputs; changing it on resume fails.

## Development measurements

Every epoch measures fixed disjoint reference/content windows from the reserved AMASS clips, seeds 101/202, first/last diffusion timestep, with evaluation mode and training RNG restored afterward. W&B records `development/amass/mse` and `development/amass/<subset>/mse`; the aggregate gives equal weight to collections. Per-clip details are saved under `amass_development/epoch_NNNN.json`. Existing 100STYLE development evaluation remains separate. These are denoising diagnostics, not free-rollout quality or unseen-style benchmark scores.

## Execution and gates

Job **13641217** (replacement for **13635486**): one V100, 4 CPUs, 32 GB, maximum 48 h. It first runs a 128-update diagnostic pilot into `pilot/`. An executable gate verifies the diagnostic checkpoint, frozen partition identity, finite per-source training and AMASS development metrics, and probe membership. Only on success does it start independently initialized training into `train/` for **ten complete epochs** of a 100-epoch config. It never resumes either the pilot or the old exploratory model. Later continuation requires review; nothing else is queued automatically.

- Snapshot: `$CLUSTER_SCRATCH/amass/partition_v3_20261031/source`.
- Source archive SHA256: `8a22b5ddc60c453fd03706a92642043a896d21847876ef971979f6800f93aac1`.
- Source-hash manifest SHA256: `df2a2932d9c5038a7e788d85fdd9f65a9201d3eb25788e5994a1c2b67e9c2df2`; all 73 listed inputs checked at allocation startup.
- Output: `$CLUSTER_SCRATCH/runs/cross_amass_partition_v3_20261031/{pilot,train}`.
- Log: `$CLUSTER_SCRATCH/amass/partition_v3_20261031/training_13641217.log`.
- Local receipts: `runs/carc/cross_amass_partition_v3/`.

Validation: full suite **406 passed / 3 skipped**; the focused protocol suite subsequently passed all four tests, including one added end-to-end trainer/checkpoint test. Tests cover deterministic evaluation and RNG restoration, partition/probe disjointness, identity changes, unreviewed error rejection, and persisted development outputs. Shell syntax and `git diff --check` pass.

Next: verify allocation startup, pilot gate, first full-epoch outputs and source-specific development trends. Compare with the exploratory run only on its valid shared metrics; never present the latter's AMASS pool as held-out. General agent-loop authorization enforcement remains unfinished; keep the loop stopped pending that work.

Recovery validation (2026-11-01 UTC): **407 passed / 3 skipped**, shell syntax and diff checks passed. Implementation committed as `3447227` and pushed to origin/main. Exploratory job **13635063** completed 10 epochs cleanly (exit code 0:0, elapsed 12:33:52, 100style MSE: 0.00416, AMASS training-pool MSE: 0.00618).

## Training completion and final metrics (2026-11-01 UTC)

Authorized partition-v3 training job **13641217** completed all 10 epochs cleanly (187,540 steps, exit code 0:0) at 2026-11-01T16:57:53+00:00.

- **Checkpoints and logs**: Output directory `$CLUSTER_SCRATCH/runs/cross_amass_partition_v3_20261031/train`, Slurm log `$CLUSTER_SCRATCH/amass/partition_v3_20261031/training_13641217.log`.
- **W&B run**: `cross-amass-v3-fresh` (ID: `bfeufgok`, URL: `https://wandb.ai/<wandb-entity>/walk-like-that/runs/bfeufgok`).
- **Final metrics (epoch 10)**:
  - 100STYLE training MSE: **0.00416**
  - 100STYLE development MSE: **0.0039**
  - Held-out AMASS development aggregate MSE: **0.00534**
  - Per-collection AMASS development MSE:
    - CMU: **0.00309**
    - BioMotionLab_NTroje: **0.00350**
    - KIT: **0.00387**
    - BMLmovi: **0.00605**
    - MPI_HDM05: **0.01017**

Both partition-v3 (**13641217**) and exploratory (**13635063**) runs completed without divergence or data-loader errors. Partition-v3 achieves 0.00534 MSE on held-out AMASS development clips with strict partition and probe integrity preserved. Local receipts are recorded in `runs/carc/cross_amass_partition_v3/jobs.json` and `runs/carc/cross_amass_full_v1/jobs.json`.

## Benchmark evaluation audit correction (2026-11-01 Pacific)

The prior benchmark analysis is withdrawn. Job **13657734** evaluated a legacy **100STYLE** manifest, not AMASS. Its `heldout` group contains Aeroplane/Dinosaur, both trained by all100, and its aggregates mix training/development/test clips. Several previously transcribed metrics disagreed with the raw report. No unseen-style, held-out AMASS rollout, natural-contact, or paper-equivalence claim is supported by that benchmark.

The ten-epoch training checkpoint and its actual held-out AMASS denoising metrics **are verified**. See the [independent audit, corrected numbers, learning curves, and continuation requirements](AMASS_PARTITION_V3_AUDIT.md). The original raw report and animations are preserved as historical diagnostics. Ten epochs is not the full 100-epoch joint schedule.
