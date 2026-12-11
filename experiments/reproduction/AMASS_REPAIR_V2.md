# AMASS repair v2 — 2026-10-31

Status: converter/loader/sampler repaired; real HumanEva geometry checks and bounded mixed-data GPU pilot passed. Full cluster cache rebuild submitted as job **13634604**; its completion and validation are the next gate. This is not a completed joint-training baseline.

## Changes

- Regress the 22 body rest joints from the supplied gender-specific SMPL-H model and all 16 fitted shape coefficients. No synthetic production rest skeleton; reject missing/incompatible models.
- Apply AMASS z-up → y-up to world rotations and pelvis translation before the shared GVHMR-to-100STYLE retargeter. Preserve body-local rest axes. Pelvis position includes the shaped SMPL-H root joint as well as translation.
- Preserve the baseline's 23 names, parents, offsets, 30 Hz timing and 348-feature representation. Store parent-local quaternions and root translation in one heading frame per trial; the loader reanchors windows.
- Build new `wlt_amass_v2` caches only. Manifest tracks source/model/converter hashes and source aliases. Deduplicate identical body rotations, translation, shape, gender and source rate. Hand-only and DMPL-only differences are deliberately irrelevant to this body-joint target; no soft-tissue deformation is modeled.
- Reject failed/incomplete/old caches, checksum changes, incorrect FPS/topology/offsets, invalid quaternion norms and nonfinite geometry at load time.
- Balanced sampling covers every 100STYLE window once per epoch and samples the same number of AMASS windows through independently randomized cycles. Seed+epoch determine selection. Ratio sampling no longer aliases even/odd source indices; AMASS populations larger than 100STYLE remain reachable.
- Require an explicit 100STYLE protocol for versioned joint training. Checkpoints and W&B record AMASS manifest identity, stride, ratio, mode and sampler seed/version. Changing/removing AMASS on resume fails. Truncated joint pilots are diagnostic-only and cannot initialize production training.
- Log per-source MSE/counts to W&B and durable epoch JSON. Launchers require explicit inputs/output, default to a bounded pilot, and use ten-epoch full-training invocations with explicit fresh/resume handling. Submit from an isolated source snapshot.

## Validation evidence

Local evidence: `runs/amass_repair_20261031/` (licensed assets/data excluded from Git).

- `geometry/metrics.json`: all **28 HumanEva clips** converted using actual supplied SMPL-H assets; source FK compared with canonical motion. Maximum difference in pelvis vertical excursion **0.004813 m**, including 120→30 Hz resampling. This checks vertical motion, not full retargeting accuracy.
- Four walking clips have median head-above-pelvis heights **0.562–0.598 m** and pelvis heights **0.911–0.999 m** across their frames, replacing the sideways/sunken output documented in the audit.
- `geometry/canonical_walking.gif`: three corrected walking references; inspected a rendered frame as well as numerical geometry. No generated-policy quality claim follows from this preview.
- `pilot_logged/`: **32 optimizer updates**, fresh candidate-v1 model, frozen local all100 partition, repaired HumanEva cache, balanced sources, stride 10. **511 100STYLE / 513 AMASS samples**; finite aggregate reconstruction MSE **0.444720 / 0.452787**, respectively. Last displayed total loss **0.618**. These are early-training diagnostics, not convergence results.
- `pilot_summary.json`: dataset/protocol/cache hashes and diagnostic-only checkpoint status. Pilot W&B disabled; metrics saved locally. Frozen all100 development MSE **0.288806** after 32 steps is only a smoke check.
- Regression coverage includes actual-world yaw invariance, FK consistency, beta-dependent geometry, duplicate removal, failed builds, cache corruption/FPS/offset/quaternion rejection, epoch coverage, AMASS populations larger than the style population, and resume provenance changes.

## cluster rebuild receipt

- Job: **13634604**, CPU main partition, 2 CPUs / 32 GB / 12 h maximum. No GPU training job submitted.
- Source snapshot: `$CLUSTER_SCRATCH/amass/repair_20261031_v2/source`.
- Source archive SHA256: `6e53853feadf435a49a9ffc767618bfd0320c10291d31777f20d78aa8f62842e`.
- New output: `$CLUSTER_SCRATCH/amass/canonical_j23_v2_20261031`.
- Log: `$CLUSTER_SCRATCH/amass/stage_13634604.log`.
- Private SMPL-H assets copied to the same user's cluster account; all three model hashes and target-skeleton metadata hash verified after transfer. No licensed assets committed/published.
- Full tests: **403 passed, 3 skipped**, with three expected contact warnings in synthetic tests. Shell launchers pass `bash -n`; `git diff --check` passes.

## Remaining gates before long training

1. Finish the full cluster rebuild into a new directory; inspect any failed sources rather than silently skipping them. Verify deduplicated subset counts and model hashes.
2. Inspect representative new-cache clips from every subset (HumanEva validation alone cannot establish all-subset correctness), then run the bounded cluster pilot with the frozen all100 cluster pickle and matching manifest.
3. Freeze AMASS development clips independently of training (prefer subject/source separation), record the mixture as an implementation choice, and add per-source development diagnostics. Current per-source losses are training losses; the existing development evaluator remains 100STYLE-only.
4. Review throughput/memory and geometry, then schedule fresh joint training and continuation chunks. Never resume the rejected v1 cache/checkpoint or the truncated diagnostic pilot. Preserve the existing all100 model for comparison.

The paper does not specify its exact AMASS mixture, split or retargeting recipe. Rest-bone calibration, leg-length scaling, trial-level floor alignment, and the 1:1 mixture remain explicit approximations rather than claims of author-identical implementation. Do not infer unseen-style generalization from this short pilot.
