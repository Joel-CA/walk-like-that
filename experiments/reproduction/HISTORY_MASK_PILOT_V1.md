# Proposed bounded history-masking pilot v1

**Completed and independently assessed on 2026-11-10: NO-GO for extension/promotion.** See [paired comparison](HISTORY_MASK_PILOT_COMPARISON_20261110.md). Frozen protocol and original launch evidence remain below. This follows [training-mode gradient audit](TRAINING_GRADIENT_AUDIT_20261109.md). Its purpose is to test whether additional history-masked supervision changes the abrupt style-blending response. It is a research ablation beyond the paper's stated15% masking, not a replacement baseline or proof of improved reproduction fidelity.

## Fixed comparison

- Parent: verified joint epoch100, step1,875,400, SHA256 `3aac342b6b27639a908da579bae40049e0c36d7f096a52297727c1e48d35ab47`.
- Two arms: unchanged history mask probability0.15 (continuation control), versus0.30. Both pose and difference inputs share the mask as in the existing implementation. Keep model, objective, attention, batch size, optimizer state, learning rate1e-4, data and source-mixture settings unchanged.
- Two paired continuation seeds:4021 and4022. Each seed starts both arms from identical model/Adam state, batch order, sampled reference windows, diffusion noise and random draws. Different mask probabilities threshold the same uniform draws. Verify batch/reference/noise fingerprints rather than assuming pairing from seed names alone.
- Budget: **2,000 optimizer updates per run**, four runs total, each ending at global step1,877,400. This is a bounded adaptation pilot, not another100-epoch training campaign. No automatic extension or promotion.
- Preserve the frozen 100STYLE clip and AMASS source-folder partitions. No development or test gradients may update weights. Keep the flagged CMU example a development diagnostic; do not use it to tune individual loss weights.
- Create separate outputs and W&B runs. Save parent checkpoint/data/partition/objective hashes, explicit configuration delta, source snapshot, input-order fingerprints, finite-loss/gradient telemetry, observed masking rates, actual sample counts and final-update attestation.

## Required implementation before any submission

The production trainer deliberately binds its configuration to the frozen data manifest. It rejects changed masking/epochs and a changed parent protocol hash. A dedicated ablation entry point must:

1. Validate the unchanged parent checkpoint against its original config, objective, dataset and partition manifests.
2. Accept only an explicit masking-probability delta and a separate update budget/seed; do not pretend that a changed training schedule is the original reproduction protocol.
3. Restore model and Adam state exactly. Record continuation random seeds and actual paired-data/noise checks.
4. Enforce the exact update cap and mark checkpoints **diagnostic-only** so they cannot silently initialize or replace baseline training.
5. Test rejection of changed datasets, partitions, objectives, unexpected settings and invalid parent checkpoints; test parent-state restoration and deterministic paired sample ordering in a tiny synthetic run.
6. Stage an immutable source/input plan on cluster and check available storage before submitting. Do not overwrite the completed campaign or restart its supervisor.

Do not bypass or weaken the production trainer's existing provenance checks to make the pilot run.

## Frozen evaluation and go/no-go proposal

Evaluate final checkpoints against the unmodified parent and their matched 15% continuation controls using the existing three style pairs, three evaluation noise seeds, centered references, independent blend grid, endpoint-history steering schedule and attention defaults from [pose-attention protocol](POSE_ATTENTION_ABLATION_20261109.md). Use the frozen development denoising probes for both datasets; do not select on final-test results. Render the same GIF panels.

Frozen exploratory screening gates (2026-11-10, before submission):

- The30% arm should lower Aeroplane/Dinosaur's own-endpoint-normalized maximum sampled pose slope by at least20% relative to its matched15% control in **both** continuation seeds. This is a practical diagnostic threshold, not a paper metric or statistical significance claim.
- Endpoint pose span must remain within90–110% of the matched control; inspect endpoint fidelity and reference imitation rather than rewarding style collapse.
- For each other tested pair, own-endpoint-normalized maximum sampled slope must not increase more than10% against its matched control in either continuation seed. Compare individual curves as well.
- Mean command error, seam/acceleration proxies and pooled toe sliding should not worsen more than10% relative to matched controls; for position error allow an absolute0.2cm tolerance to avoid overinterpreting tiny changes. Toe contact coverage must stay within five percentage points of its matched control; undefined measurements cannot pass the gate.
- Neither dataset’s frozen macro development MSE may increase more than5% versus its matched control. Visual review must not show broad regression. Passing these small-sample gates would justify a larger controlled study, **not** changing the baseline automatically.

If blending does not improve, do not simply extend unchanged pilot training. Record the null result and reconsider the conditioning/training hypothesis. If results vary between seeds or trade off motion quality, retain baseline defaults and review the evidence before further compute.

## Runner and launch implementation

`walk_like_that.train_mask_pilot` is a separate entry point. It validates the parent against the unchanged frozen manifests before creating a runtime config with only the allowed masking delta. Model and a deep copy of Adam state are verified by device-independent digests. Exact update caps, Adam step attestations, per-step input/reference/noise/RNG fingerprints, nested mask checks, source counts and diagnostic-only output checkpoints are enforced. A treatment requires its completed matched control and fails before an update if pairing diverges.

Both arms use deterministic math attention with the same backend settings; the production trainer is unchanged. Diagnostic preview labels show pilot seed/mask/update count rather than claiming a completed epoch. Each run has a V100 allocation capped at two hours; runs are submitted in a dependency chain so no treatment can start without its control. W&B runs are separate. No automatic retry, extension, baseline promotion or campaign-supervisor restart is configured.

The final three-pair interpolation/steering evaluation remains a separate follow-up after checkpoints and pairing receipts are verified. Allocation completion includes training, the frozen development denoising probes and a short W&B preview; completion alone is not evidence that the pilot passes the screening gates.

## Submission and initial verification (2026-11-10)

| Job | Seed | Mask probability | Dependency | First verified state |
| --- | ---: | ---: | --- | --- |
| 13960777 | 4021 | 0.15 | none | RUNNING, initial input validation |
| 13960778 | 4021 | 0.30 | afterok:13960777 | PENDING Dependency |
| 13960779 | 4022 | 0.15 | afterok:13960778 | PENDING Dependency |
| 13960780 | 4022 | 0.30 | afterok:13960779 | PENDING Dependency |

All four scheduler limits verified at02:00:00. Source implementation commit: `0fc749eeaef6013036cd6bf77141b01e4b6ab7c6`. The78-file snapshot and parent/style-data/cache-manifest hashes were verified before submission; each allocation additionally revalidates the frozen source, parent state and all selected AMASS training files. Snapshot: `$REMOTE_REPO/runs/history_mask_pilot_v1_20261110/source`; outputs are in the sibling `outputs/` directory. Source files are read-only.

Plan SHA256: `7d77e6276bb20d3cf259e01afb2c64925c79aa209f75f0d500f7099fae7e1f5e`. [Launch plan and receipts](history_mask_pilot_v1_launch.json). Local operational receipts: `runs/carc/history_mask_pilot_v1_20261110/`.

Validation: **483 tests passed, three skipped**, plus exact restoration checks on the real epoch100 model/Adam state. The synthetic paired run verifies data/reference/noise/RNG identity, nested masks, exact update counts and deterministic control replay; a deliberately corrupted fingerprint fails before an optimizer update. Diagnostic checkpoints cannot serve as pilot parents. Production trainer guards remain unchanged.

The one-shot submission helper initially encountered cluster's system Python3.6 before executing any scheduler command. The zero-job receipts and queue were verified, then the configured environment Python submitted the four jobs once. This was a submission-tool compatibility issue, not a training failure or duplicate launch.

W&B authentication verified for `<wandb-entity>`; each allocation creates a separate `walk-like-that` run with a `mask-pilot-v1-` name. Actual run IDs are recorded in each arm's `wandb.json` once its data checks finish. An allocation being RUNNING does not imply optimizer updates have begun.

At the final launch check, job13960777 was RUNNING at4:54 elapsed, with no `started.json`, W&B run ID or optimizer-update log yet. It had not reached the post-data-validation checkpoint. Startup validates all10,682 AMASS training cache entries before initializing W&B; keep scheduler state distinct from confirmed optimizer progress. The other three jobs remained PENDING Dependency.
