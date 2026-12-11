# Consolidated scientific decision — Option A approved

Prepared 2026-10-24 UTC. **Option A approved 2026-10-25 UTC**, with the exact response recorded below. This scoped acceptance supersedes the pending decision; pilot submission remains conditional on the prerequisite reconciliation and provenance checks below.

## Decision and recommendation

**A (recommended): provisionally retain all five adaptation-v1 assumptions below for a labeled comparison baseline, and authorize only the bounded timing pilot below once the existing all100 run reaches epoch 100.** No scientific code/config changes are proposed. Acceptance permits analysis of this adaptation; it neither establishes author equivalence nor waives heel geometry, physics tracking, or any completion milestone. Additional full evaluation, unseen90_10 training, independent seeds and ablations require a subsequent concrete compute decision informed by pilot timing.

**B: hold new evaluation/training pending author evidence or validated geometry.** Keep inspecting the existing approved jobs; prepare source/asset evidence without external communications. New GPU budget: zero. Missing author details may remain unresolved indefinitely.

**C: revise specified assumptions first.** Name the rows to revise and any preferred values/source evidence. Prepare a versioned replacement and its budget for review before implementation or launch. Preserve v1 and existing jobs. New GPU budget at this decision: zero. Changing objective, representation or training partitions would require fresh training; changing the classifier would require a separate evaluator version and untouched evaluation design.

## Exact assumptions covered by A

| Choice | Paper evidence | Proposed retained implementation and consequence |
| --- | --- | --- |
| Objective | §4.1 names reconstruction, velocity, joint consistency and foot sliding with CAMDM citation; A.1/Eq.6 adds explicit link state. Complete weights/reductions are not specified. | `camdm_adapted_v1` in OBJECTIVE_V1.md: equal feature MSE; per-frame rotation/FK velocity; FK-to-target geometry; predicted FK-to-explicit position/orientation consistency; reference-derived ankle velocity contact at 0.01 m/frame, xyz foot displacement averaged including noncontacts. All four auxiliary weights = 1. This is a tested interpretation, not the author equation; gradient imbalance remains a limitation. Preserve 30 FPS, SI positions and scale 1. |
| Skeleton/heel | A.1 describes humanoid spherical joints; A.3 evaluates contact using heel height below 1 cm. | Raw 100STYLE 23 articulated joints, named RightAnkle/LeftAnkle centres for training. Evaluation remains explicitly an ankle-centre proxy with height threshold 1 cm, coverage and null for no contacts. No invented heel offset. Prior real-data audit had 0/1,140 height contacts, so this can yield no usable sliding score. Actual heel geometry/retargeting remains an open fidelity milestone. |
| Classifier | A.3 uses pre-head features of a classifier trained on 0.25-second windows for per-style FID, accuracy and transition success; architecture is unspecified. | Frozen two Conv1d layers, width128/kernel3/GELU, temporal mean, 128-feature embedding; 8-frame windows at 30 FPS (0.267s), epoch16 selected on validation macro accuracy. Validation/test macro 91.25%/89.63%; seven test styles <50%. Preserve all styles and real-data confusion report. Any post-switch destination label within 5s counts as success; also report latency/post-switch accuracy. Shared classifier bias affects FID and accuracy; raw scores are not directly comparable to the author's classifier. |
| Splits/sampling | A.3.1 withholds ten randomly selected styles; §4.1 samples separate content/style windows from the same sequence. Author identities, clip partitions, batch size and exposure are not specified. | Keep DATA_PROTOCOL_V1.md manifests: all100 610/100/100 train/dev/test clips; unseen90_10 550/90/100. Holdouts Angry, Balance, BentForward, Flapping, LookUp, Morris, Penguin, RaisedRightArm, SlideFeet, Superman. Hash ranking excludes prior development styles Aeroplane/Dinosaur. Stride5 windows, length-weighted clip exposure, batch32, seed42, uniform integer style length30–150, same-clip reference preferring nonoverlap. 100 epochs: 937,700/all100 or 844,200/unseen updates. Fixed epoch100 selection. This freezes the split choice, not permission to launch unseen training. |
| Commands/evaluation | A.3 specifies random commands, 20 minutes/style, five 5s+5s transitions per ordered distinct pair, attention (+2,-1). It does not specify kinematic command ranges/cadence. A.2's policy-data generation cadence is a different experiment. | PCG64, commands every2s, independent uniform heading-local vx=[0,1.2]m/s, vy=[-0.3,0.3]m/s, yaw rate=[-0.6,0.6]rad/s. Frozen shared streams/references/seeds; Neutral initial history, 150-frame references, correction enabled, eight diffusion steps, overlap3. No backward commands: coverage of backward-motion styles may be limited. Report imposed-condition and original-command errors separately. Do not tune this distribution against final generated scores. |

## Concrete pilot and budget under A

Prerequisite: reconcile squeue/sacct, receipts and partial outputs; verify successful completion of the existing two stages, fixed epoch100 checkpoint metadata/hash, frozen manifest/schedule/classifier identities and a new isolated pilot source manifest. Existing jobs are 13327030/13327031, root `$REMOTE_REPO/runs/reproduction-all100-20261023-v1`; receipts remain authoritative. Last scheduler observation was 2026-10-24 00:24 UTC, RUNNING/PENDING Dependency, not a current completion claim.

Submit **one V100, four CPUs, 32GB, at most 01:00:00 wall time = 1 allocated GPU-hour**, with no automatic retry, array expansion or follow-on submission. Write intent and exclusive submission receipt first; an ambiguous submission triggers read-only reconciliation. A timeout preserves incomplete outputs and does not authorize resubmission. Queue time is not GPU execution time. No new training or classifier fitting.

Exact case selection is frozen by index, not chosen for quality:

1. `transition --start 0 --count 5`: Aeroplane → Akimbo, repeats0–4, each 10s (1,500 total frames).
2. `single --start 0 --count 1`: Aeroplane, full continuous1,200s (36,000 frames).

Run these sequentially within the same one-hour allocation via the existing `walk_like_that.evaluation.reproduction_generate` module. Both use identical required arguments from EVALUATION_PROTOCOL_V1.md: verified final checkpoint, receipt dataset, saved cluster data manifest, `evaluation_schedule_v1.json`, frozen classifier and `classifier_frozen_v1.json`. Use a new output root `runs/reproduction/all100_v1_budget_pilot_v1` in the isolated pilot snapshot; do not overwrite training or any existing case. Resolve exact final checkpoint and copied artifact paths from completed receipts before submission. Required CLI additions relative to the documented command are solely the `--kind`, `--start`, `--count` and new `--output` values above; **scientific code/config diff: empty**.

Record elapsed seconds separately for each invocation, GPU model/allocation, peak memory if available, file bytes and hashes, completed/required cases, and all failures. Keep generated outputs as a pilot, with no aggregate final score or checkpoint selection. Do not modify assumptions based on these final-weight outputs. Before any later reuse as scheduled evaluation cases, verify exact identities/hashes and avoid double counting.

The full schedule is 3,600,000 single-style frames plus 14,850,000 transition frames = **18,450,000 frames (170.83 motion-hours) per checkpoint**, excluding tracking evaluation. These are motion duration, not compute estimates. With completed pilot timings `T_single` for one single case and `T_transition5` for five transitions, a preliminary serial generation estimate in hours is `(100*T_single + 9900*T_transition5)/3600`; repeated startup makes this only a planning estimate. Separately budget full FID/scoring, storage, I/O, style-dependent variation and margin. If either pilot kind fails/times out, report that limit instead of extrapolating an invented throughput. Full evaluation compute is **not approved** by A.

For orientation only, the existing training receipt reserves two48h stages = 96 V100 GPU-hours ceiling; ~11.6h at epoch23 suggests roughly50–55h/all100 run if throughput persists, not a measured completion or a future allocation. A new unseen90_10 run has 844,200 updates and would need its own bounded submission proposal. Repeats, ablations and physics remain outside this pilot budget.

## Evidence and acceptance record

Local supplied paper `Walk_Like_This_Corl.pdf`, SHA256 `f942c640e63ada7adfac018dae58c3e546e528618a393848a16785a31d30d499`; directly inspected §§4.1, A.1, A.3 and A.3.1. Supporting records: LOSS_AUDIT.md, OBJECTIVE_V1.md, CLASSIFIER_PROTOCOL.md, CLASSIFIER_RESULTS.md, DATA_PROTOCOL_V1.md, EVALUATION_PROTOCOL_V1.md and candidate_v1.yaml in this directory. Executable schedule/generation: `walk_like_that/evaluation/reproduction_schedule.py` and `reproduction_generate.py`; proxy contact behavior: `foot_sliding.py`.

No current scheduler query, new source search, new experiment or remote mutation was performed for this decision. Existing evidence is sufficient to expose assumptions, not resolve author intent. No installed skill applies to this scientific protocol decision; no AGENTS.md was found in repository or ancestors.

**Human response received:** controller-supplied feedback, source `telegram`, message ID `6`, timestamp `2026-10-25T19:19:16.461724+00:00`:

> Approve option A in SCIENTIFIC_DECISION_V1.md: retain the documented provisional assumptions and authorize only the one-V100-hour pilot after verifying epoch 100 completion.

This approves provisional retention of the five assumptions and only the exact pilot above: five Aeroplane→Akimbo transitions and one continuous 20-minute Aeroplane rollout, sequentially in one V100 allocation capped at one hour. Completion and provenance prerequisites remain unverified as of this acceptance-record action; no pilot has been submitted. Full evaluation, additional training, independent seeds, ablations and physics compute require separate decisions. Author equivalence remains unresolved; completion acceptance remains a separate paper-to-code review covering physics as well as kinematics.

Next action: read the authoritative all100 submission receipt, then reconcile the existing jobs and epoch100 artifacts before preparing any pilot submission.
