# Full all100 kinematic evaluation — approved subject to prelaunch checks

Prepared 2026-10-26 UTC from completed pilot **13450530**. The human's prior Option A approval covered provisional retention of five adaptation-v1 assumptions and only the one-hour pilot. The additional compute below was approved on 2026-10-26, subject to all prelaunch checks; it does not resolve author equivalence, heel geometry, physics tracking or completion acceptance.

## Scoped approval — 2026-10-26 UTC

The controller supplied an **Option A** response at **00:55:03 UTC** to the scoped A/B/C budget question. This authorizes one frozen epoch100 all100 evaluation retaining the five provisional assumptions, capped at ten serial one-V100/four-CPU/32GB/12-hour generation allocations, one four-CPU/32GB/eight-hour CPU scoring allocation, and 50 GiB additional outputs. All documented prelaunch checks remain mandatory; no automatic retries, additional training or physics compute are authorized. The approval does not establish author equivalence or accept reproduction completion.

No full-evaluation job has been submitted. Pilot payload validation is complete. The [scoring audit](SCORING_AUDIT_V1.md) supports memory feasibility and identifies required external full-coverage/provenance guards. Next prerequisite: implement/test those guards and external orchestration; provenance/resource/quota checks and fresh submission reconciliation remain outstanding. The original options and exact experiment below define the approved scope.

## Storage-budget amendment — 2026-10-26 UTC

The subsequent scoped authorization permits raising the output ceiling. The operational choice is **100 GiB (107,374,182,400 bytes)**, twice the original allowance and approximately 4.27 times the pilot's 25,132,626,400-byte extrapolation. This supersedes the 50 GiB storage figure in the historical decision below; generation/scoring allocation counts, time and memory limits, scientific assumptions and no-retry policy remain unchanged. No new evaluation was submitted by this amendment.

The external serial guard and `StorageBudget` default now use 100 GiB. This is a budget/abort threshold, **not an enforced filesystem cap**. Raising it does not prove a finite write-growth reserve or authorize consuming the user-wide 10,100 GiB scratch quota. The isolated-cap or bounded-writer enforcement gate remains open, along with concrete root/bundle pinning and fresh prelaunch reconciliation. Existing frozen scientific and pilot snapshots remain unchanged.

Next bounded action: prepare a concrete bounded-writer design covering payloads, logs, temporary files, failure records and aggregate accounting without modifying frozen scientific code; assess feasibility before implementation. Dedicated site enforcement remains an alternative. No repeated budget approval is needed for work within this amended ceiling.

## Software-only storage authorization — 2026-10-26 UTC

The controller supplied explicit user authorization at **17:38:37 UTC** to proceed without a dedicated site quota, virtual disk, FUSE mount or formal filesystem containment proof, using ordinary directory writes and existing software checks under `$CLUSTER_SCRATCH` or the designated run root. **This supersedes the hard-enforcement gate and backend-evidence handoff above and in the storage/runtime design records.** No further site-cap or confinement evidence is required for this evaluation. The 100 GiB software abort threshold remains; overshoot is possible and no hard-cap claim is made. Free-space checks remain useful operational checks, not a requirement to obtain a dedicated quota.

`StorageBudget` is the implemented aggregate accounting/watchdog hook. The pure admission ledger is a tested standalone library, not integrated write mediation; this authorization does not make it a filesystem enforcement mechanism or require completing the deferred broker design. Existing scientific snapshots and compute/no-retry limits remain unchanged. The scoped approval above already retains the five provisional assumptions for this one all100 evaluation; author equivalence and broader reproduction milestones remain unresolved, but do not require repeated approval for this frozen evaluation.

### Remaining prelaunch verification checklist

- Pin one canonical exclusive evaluation root, concrete plan, immutable inputs/scientific snapshot and external runtime bundle. Keep all new attempts, scheduler logs and temporary/cache writes under that root using ordinary path configuration; formal containment is waived.
- Implement and test the live Slurm entry point and bounded site adapters around the existing serial/runtime/verification/audit/scoring libraries. Wire `StorageBudget` into runtime execution; sanitize SBATCH overrides, verify the CPU partition and actual allocation, and retain exact per-shard inventories. The libraries currently expose trusted hooks and are not a runnable live launcher.
- Before each submission, reconcile fresh queue/accounting, authoritative receipts and partial outputs under the exclusive submission lock; check pinned hashes, stopped predecessor writers, resources, free space and inode availability. Retain an exclusive durable intent before one sbatch attempt; ambiguous submission requires read-only reconciliation, never retry.
- Preserve ten serial generation allocations and one scoring allocation, full 100-single/49,500-transition coverage, and existing scoring integrity gates. No new training, seeds, scientific edits or physics compute are authorized.

Next bounded action: implement and test the concrete allocation entry point around existing runtime adapters, with no submission. Root/plan/bundle pinning and fresh remote reconciliation follow before launch. No remote state was refreshed in this documentation checkpoint.

## Options (decision as presented)

**A (recommended): authorize the full frozen all100 epoch100 kinematic evaluation**, retaining exactly the five provisionally accepted assumptions in [SCIENTIFIC_DECISION_V1.md](SCIENTIFIC_DECISION_V1.md). Ceiling: **120 V100 GPU-hours** for generation, plus **one CPU-only scoring job of four CPUs/32GB/eight hours (32 CPU-hours)**, and **50 GiB of additional output space**. Generation also reserves four CPUs/32GB per job (up to 480 accompanying CPU-hours). At most one GPU job runs at once. Approval is conditional on the prerequisite checks below; no automatic retries or budget extensions. This is one checkpoint/seed, not new training, unseen90_10, ablations or physics compute.

**B: hold full evaluation at zero new compute** and inspect the six existing pilot outputs before reconsidering this proposal. This can validate output structure and provenance but cannot establish performance across styles or time full-scale scoring. Read-only inspection is already permitted; this option deliberately defers spending.

**C: revise named scientific assumptions or the budget first.** Specify which objective, skeleton/heel, classifier, split or command assumption to change, or a smaller compute ceiling. Prepare a versioned proposal before dependent implementation or launch; do not silently reduce required coverage to fit a smaller budget.

## Measured evidence and extrapolation

Pilot sacct: COMPLETED 0:0, 407 seconds on Tesla V100-PCIE-32GB; wrapper: 405.496 seconds including preflight. Six cases completed. Retrieved record hashes and all six pilot NPZ/report payloads are now independently verified; see [payload audit](PILOT_PAYLOAD_AUDIT_V1.md). No peak GPU/host memory was measured.

| Kind | Measured subprocess time | Measured NPZ + JSON bytes | Full case count | Linear estimate |
| --- | ---: | ---: | ---: | ---: |
| Continuous 20-minute Aeroplane | 263.857490s / one case | 48,560,899 | 100 | 7.329375 GPU-hours; 4,856,089,900 bytes |
| Aeroplane→Akimbo, five 10-second repeats | 30.259689s / five cases | 2,048,135 | 49,500 | 83.214146 GPU-hours; 20,276,536,500 bytes |

Total **90.543520 GPU-hours**, **25,132,626,400 bytes = 25.133 GB = 23.407 GiB**, and 99,200 case files. Formula: `(100*T_single + 9900*T_transition5)/3600`. The proposed 120-hour ceiling is 32.53% above this estimate. The 50-GiB output allowance is over twice measured-size extrapolation, excluding existing datasets/checkpoints and any optional second archive/copy. Verify actual free space, quota and inode allowance before staging.

These are planning estimates, not confidence bounds. Only one style/pair was timed. Subprocess startup, validation, compression, disk I/O and transition classification are included; amortizing startup across larger shards may reduce time, while other styles or filesystem load may increase it. CUDA/preflight overhead is outside the generation formula. Final single-style FID/accuracy/proxy metrics and transition aggregation were not timed. The CPU scoring allowance is a chosen hard ceiling, not measured throughput. Frozen `evaluate.py` runs the classifier on CPU, so no extra scoring GPU allocation is proposed. Queue delays are unknown; serial generation would take about 3.77 execution-days at the point estimate.

Recompute the estimates and exact shard coverage with:

```bash
.envs/walk-like-that/bin/python runs/carc/reproduction_budget_pilot_v1/budget_analysis/analyze.py
```

The script verifies all 24 complete retrieved record hashes, the six-case inventory and gap-free/nonoverlapping schedule partition. Outputs and input transcript checksum: `runs/carc/reproduction_budget_pilot_v1/budget_analysis/analysis.json`.

## Exact proposed experiment

Scientific code/config diff: **empty**. Use the same 95-file isolated scientific snapshot and all input hashes in pilot `attempt/runtime_plan.json` / local `pilot_plan.json`; resolve actual path names from the pilot bundle and receipt, not a mutable working checkout. Final checkpoint SHA256 `9622fa9d384afa8fed817fcc1db06e24816be6b001b346759fc034230cdce245`, epoch100, 937,700 updates. Classifier SHA256 `3b115bce6309c2a992df64876c6ca57273c634db6614601cf53015d8d84f8b66`; schedule canonical SHA256 `913f517017d77e6eec5ec690b8a4e4ea7c1cf925bae764f4ffb80547fdc3bc5d`. All five prior assumptions remain provisional with their recorded limitations.

Proposed new exclusive remote root: `$REMOTE_REPO/runs/reproduction-all100-evaluation-20261026-v1`. Ten generation allocations, each one V100 / four CPUs / 32GB / **12 hours**, no requeue. For shard index `i=0..9`, sequentially run the frozen `walk_like_that.evaluation.reproduction_generate` with the identical pilot input arguments and `--device cuda`, changing only:

- Output: `outputs/shard_XX` under the new root.
- Single invocation: `--kind single --start 10*i --count 10` (substitute computed integers).
- Transition invocation: `--kind transition --start 4950*i --count 4950`.

The exact numeric shard table is in `analysis.json`. This covers all 100 singles and all 49,500 transitions, with 18,450,000 total frames. Pilot files remain separate; regenerate those six cases in the new final evaluation to avoid reuse/double counting. Budget includes that regeneration. Each case is durably saved; a failed or timed-out shard preserves partial files. Launch shards sequentially after reconciliation of the previous job, without retrying a failed shard. Stop for review on failure, uncertain submission or unexpected provenance; approval does not authorize replacement allocations.

After generation, verify every expected case identity, NPZ/report checksum and checkpoint/data/classifier/schedule identity. Build a verified index (or exclusive symlinks) for single and transition directories without copying payloads. Run frozen `walk_like_that.evaluation.evaluate` on singles with `--require-validated-classifier --classifier-acceptance` and the same data/classifier; run `summarize_transitions` on transitions. Require 100/100 single cases and 49,500/49,500 transitions before reporting complete macro results. Preserve raw reports, per-style/pair coverage, undefined proxy sliding, classifier limitations and execution/provenance records. Report missing cases explicitly if the budget expires.

## Prerequisites and authorization boundary

Before launching, independently retrieve/check the existing six pilot NPZ/report payloads against inventory hashes, expected shapes, finite arrays, case identity and exact switch/condition traces. Do not tune the model or commands from these final-weight outputs. Audit frozen scoring for full-count coverage and memory behavior, then prepare/test only the external sharding, logging, provenance/coverage and submission wrapper. Any scientific change requires a new decision. This proposal does not claim that the full-evaluation launcher already exists.

Reconcile queue, receipts and partial outputs; verify checkpoint/snapshot/input hashes, resources and storage quota; write intent and exclusive submission records before each new job. Use fresh bounded SSH and preserve all historical/running snapshots. If any prerequisite fails or 32GB is inadequate, stop and prepare a revised plan. The CPU-only scoring allocation has no automatic retry. No job was submitted and no remote state was changed while preparing this proposal.

This separate permission was required by the user's loop policy and the exact prior acceptance: “authorize only the one-V100-hour pilot”. Full evaluation was explicitly reserved for a later compute decision. Choosing A authorizes this concrete additional budget only; it is not acceptance of reproduction completion.
