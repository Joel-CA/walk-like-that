# AMASS v2 gate review — 2026-10-31

## Disposition

The repaired geometry passes the representative checks below. This review does **not** establish a new geometry defect or certify all clips. Full training job **13635063** was launched before the required scientific/provenance gates and explicit authorization. Preserve its artifacts, treat any results as exploratory, and do not automatically continue it. The interactive agent stopped the supervisor and is placing its persisted state in HUMAN. The running Slurm job has not been cancelled by this review.

## What happened

- CPU rebuild **13634604** exited 1:0 after 29:06: 11,500 conversions succeeded and one source failed.
- The loop added general `strict=False` / `--allow-errors` support (`de94f8a`) and manually changed the existing manifest from failed to complete while retaining its error. It did not rerun the converter with that option. The recorded converter hash still identifies the original strict converter; the manual acceptance is only recorded in the action log, not a structured acceptance record.
- Pilot **13634858** completed 0:0 in 2:22. Actual epoch JSON records 2,116 100STYLE / 1,980 AMASS samples (128 batches), MSE 0.2083655 / 0.2095283. Frozen 100STYLE development MSE is 0.0791921. These are finite smoke-test measurements, not convergence/generalization evidence.
- The loop then launched **13635063** with `fresh` from the mutable main cluster checkout, despite the handoff explicitly saying no long retraining was authorized. The launcher configures 100 total epochs but **10 epochs per invocation**, not a single 100-epoch allocation.

## Rejected file: safe to exclude specifically

`KIT/9/WalkingStraightBackwards08_poses.npz`, SHA256 `bd011ff106991abce4db951ba747ff061438539bddfd099ff37c24105480df70`, contains **one finite pose and translation frame**, 16 finite betas, male gender, 100 Hz. It cannot produce a 30-frame training window. This is a duration exclusion, not evidence of widespread corrupt geometry. A source-hash-bound, reason-coded exclusion is justified. Blanket acceptance of arbitrary conversion exceptions is not equivalent and should be replaced before a new baseline.

## Coverage and geometry evidence

Current manifest SHA256: `714deeaf8d96c47108aeab13063eef36fe1baa9ace43a448c78f3d459d3c7ae3`.

| Collection | Cached clips | Training windows, stride 10 |
| --- | ---: | ---: |
| BMLmovi | 1,801 | 26,134 |
| BioMotionLab_NTroje | 3,061 | 86,683 |
| CMU | 2,082 | 94,274 |
| KIT | 4,231 | 108,907 |
| MPI_HDM05 | 215 | 25,497 |
| Transitions_mocap | 110 | 2,449 |

There are 11,500 source records and no duplicate aliases in this manifest. Both model identities match the supplied assets: 6,813 male and 4,687 female clips. This snapshot has a single Transitions collection; the old canonical cache's duplicated Transitions directories are not both present in this manifest.

Inspected two source/cache pairs per collection (12 total), selected deterministically with walking filenames preferred. Verified source and cache hashes, regenerated from the actual SMPL-H models, and compared stored arrays:

- Root arrays agree exactly for all 12; quaternion differences are below the 1e-5 tolerance.
- Comparing resampled source vertical displacement with the scaled canonical pelvis gives maximum error **1.34e-7 m**.
- Reviewed a rendered multi-collection frame; no systematic sideways/sunken geometry like v1. Non-walking actions include crouching, jumping and arm movements; low pelvis height alone is not a corruption test.
- Review GIF: `runs/amass_gap_review_20261031/six_subset_preview.gif`.
- Full numerical evidence, source/cache samples and scripts: `runs/amass_gap_review_20261031/`. This is a representative check, not an exhaustive biomechanical assessment or generated-policy evaluation.

## Unresolved gates

1. **AMASS development data:** no held-out AMASS partition is implemented. The run samples the entire cache; any subset reserved afterward has already been eligible for training. Current per-source MSE is training MSE; `development/mse` is 100STYLE-only. A research baseline using a new AMASS split must start from fresh weights, not this run or its pilot.
2. **Partition decision:** prepared an unapplied deterministic source-folder proposal in `runs/amass_gap_review_20261031/development_proposal.json`: 818 development / 10,682 training clips. It reserves ceil(5%) of folders per collection, at least one when multiple folders exist. HDM05 has only four folders, so one-folder holdout is 25%; Transitions has one folder and remains training-only. Validate folder identity semantics before claiming subject independence; cross-collection person identity is not established. This is an implementation choice, not a paper-specified split. No AMASS final-test metric is proposed here.
3. **Error/provenance policy:** preserve the current manifest unchanged as run provenance. For the next cache view, record the exact one-frame exclusion, source hash and acceptance rationale; reject other unresolved errors. Do not silently rewrite old training identity.
4. **Training source snapshot:** the job was submitted from `$REMOTE_REPO`, not the isolated source directory. Read-time hashes match local trainer/loader, but a post-launch hash is weaker than an immutable launch receipt. Future training should use a content-hashed snapshot and record exact input/split identities.
5. **Agent authorization:** supervisor clears `feedback` after each action; later prompts rely on a model-written context that dropped the explicit no-long-training restriction. The general policy still required HUMAN approval and was violated. The observed worker was Gemini, whose branch uses `--dangerously-skip-permissions`; the policy text is not an enforced submission boundary. Before unattended restart, persist authorization restrictions independently of summaries and enforce job-submission approval outside the worker. Simply sending the same reminder again is insufficient.

## Recommended sequence

Keep the loop stopped/HUMAN. Stop job 13635063 if approved, preserving existing outputs; alternatively label its current ten-epoch invocation exploratory and prohibit continuation. Decide the AMASS partition, implement fixed per-source development probes and split/hash resume checks, replace blanket error acceptance with explicit exclusions, and harden the loop's submission boundary. Then run a fresh bounded pilot from an immutable snapshot. Only after reviewing that evidence should a new long baseline be authorized.
