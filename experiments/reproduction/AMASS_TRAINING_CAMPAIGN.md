# Joint-training campaign: Gemini monitoring, Codex review

Authorized by the user on 2026-11-02: monitor the ongoing joint 100STYLE + AMASS run, have Codex verify each completed segment before continuation, permit cluster-max allocations after confidence is established, and repeat until the paper's training schedule finishes.

2026-11-04: job **13684105** completed epoch51. A Codex hold requested explicit development membership evidence. The [all-epoch integrity audit](PROBE_INTEGRITY_20261104.md) passed for epochs1–51. Deployed `campaign_controller_v2_probe_integrity/` with per-epoch identity digests, explicit disjointness/training-exclusion attestations and a required `development_probe_membership` gate. Local plan migration changes only controller paths; original controller and hold receipts are preserved in `runs/probe_integrity_20261104/`. Campaign returned to REVIEW for a fresh decision; training configuration and authorized schedule remain unchanged.

## Target and scientific limits

Latest continuation: **13712985**, epochs **52–82**, maximum **48 hours**, approved by fresh Codex review after the integrity audit. The controller is in MONITOR in `wlt-training`; [review and submission receipt](probe_integrity_20261104_continuation.json).

The target is **100 total diffusion epochs**, not five elapsed days. The supplied paper states 100 epochs in Appendix A.1 (PDF p15) and A.3 (p18). Section 5.1 (p7) describes joint 100STYLE + AMASS training for the video-reference experiment. A.3's roughly five-day AMASS duration is hardware-dependent. The existing retargeting, balanced sampling, folder split, batch size and adapted loss remain documented implementation choices. Completing this campaign is not proof of author-equivalent scores, unseen-style performance, or physics-policy completion.

## Current run and immutable inputs

- Initial monitored job: **13663042**, epochs 11–20, running on `gpu-node` at deployment. Last audited checkpoint is epoch 10, SHA256 `cc0c022001ae90789fb31d7dc08c2a946b75884f67d622046d298f59cc618aff`.
- Run root: `$REMOTE_REPO/runs/partition_v3_resume_e11_20_20261101`.
- Training source and inputs are the previously verified NFS snapshot; the running code is not edited. The helper is frozen separately in `campaign_controller_v1/`.
- Remote controller archive SHA256: `af83d3de3a11c29999801352a93f497d4f9c5e34f0817587de344e8d7b3a461d`.
- Local immutable campaign parameters and mutable receipts: `runs/training_campaign/{plan.json,state.json,actions/}`. The controller rejects a changed plan hash on restart.

## Executable gates

1. The controller polls Slurm at 30-minute intervals. Gemini (`gemini-3.8-flash-high`) summarizes a bounded observation in planning/sandbox mode. It has no submission decision field. No Codex inference runs for routine polls.
2. Terminal state comes from `sacct`, not disappearance from `squeue`. A completed segment or reconciled wall-time termination requires **Codex** review. Its configured model is currently `gpt-6-astra`; it runs read-only, with no automatic permission escalation. Quota exhaustion waits for Codex rather than falling back to Gemini.
3. The remote checker independently validates pinned source/input hashes, model and optimizer finiteness/step counts, unchanged configuration/objective/protocol identities, complete epoch coverage, balanced samples, and exact disjoint development probe membership and seed/timestep coverage. Codex receives initial and immediately preceding segment curves as well as the new evidence.
4. Codex approval must identify the exact job, epoch and checkpoint SHA256. All required integrity checks must pass. A hold, failed/cancelled job, unknown provenance, repeated controller error or ambiguous submission stops automation for human reconciliation.
5. The first review is after epoch 20. Codex can retain ten-epoch invocations or explicitly permit **48 hours**, the live cluster GPU-partition maximum. The controller estimates a conservative epoch count using at least 90 minutes/epoch or the slower observed rate, with one hour of margin. The count never exceeds epoch 100. This estimate may still hit wall time; only a complete, evaluated checkpoint may be resumed afterward.
6. Only the trusted controller/helper executes a fixed `sbatch` command. Request IDs, exclusive locks and fsynced submission-intent receipts prevent duplicate launches. Ambiguous receipts are never automatically resubmitted, even after restart. Source/checkpoint identity is rechecked immediately before submission; the trainer rechecks resume provenance after allocation.
7. Per-epoch checkpoints and development reports persist on NFS. No hyperparameters, splits, objectives, seeds, architectures or input bytes change. No final-test selection, extra evaluations, ablations or physics jobs are authorized by this campaign.
8. At epoch 100, Codex reviews the final evidence. A valid final review ends this training campaign and records limitations; it does not mark the broader paper reproduction complete.

The obsolete general-purpose loop is stopped with its STOP marker retained. The campaign holds its lock too, preventing concurrent controllers. Its stale context and incorrect benchmark claims are not reused. The separate action notifier was subsequently updated to follow campaign state in `wlt-notifier-1`. It sends one-way updates to the existing paired Telegram chat; replies cannot authorize continuation. Local machine uptime and cluster/VPN access are required for monitoring and continuation; Slurm jobs themselves continue independently.

## Validation and live startup

**437 tests passed / 3 skipped**. Coverage includes required integrity checks, Codex-only approval, quota waiting, checkpoint-bound reviews, final-epoch bounds, timeout/partial-epoch handling, probe coverage, completed-job accounting fallback, stdin request transport, durable submission intent and duplicate rejection.

Live read-only checks validated the actual epoch-10 reports, source hashes and optimizer steps, and recovered its completed Slurm accounting. A Codex structured-output smoke test returned hold for the active job and was not used as scientific approval. A live Gemini monitoring cycle succeeded with no alert. Initial Gemini effort mismatch was corrected before deployment; it caused no inference or remote mutation. No new training job was submitted during this controller setup.

Runtime instructions: [supervisor README](../../scripts/reproduction_loop/README.md).
