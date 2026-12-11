# Partition-v3 ten-epoch audit — 2026-11-01 Pacific

Verdict: the joint 100STYLE + AMASS ten-epoch training is valid as a bounded development run and its checkpoint is a sound candidate for continuation. The subsequent benchmark is **not valid evidence of held-out AMASS or unseen-style generalization**, and the loop's claims of a completed full-schedule joint baseline are incorrect. No training was submitted or resumed during this audit.

## Verified training evidence

Read-only cluster inspection confirms job **13641217** completed with exit 0:0 in 12:28:26. The queue was empty at audit time. The loop state names **13651167** as training; Slurm accounting shows that ID belongs to an unrelated job and must not be used as provenance.

- Final checkpoint: epoch index 9 (ten completed epochs), 187,540 optimizer updates, `diagnostic_only=false`, configured total 100 epochs.
- SHA256: `cc0c022001ae90789fb31d7dc08c2a946b75884f67d622046d298f59cc618aff`. Original checkpoint, NFS evaluation copy, and evaluation report provenance agree.
- All model tensors and optimizer state tensors are finite; 110 optimizer parameter states and all saved RNG fields are present. This is a metadata/integrity check, not a resumed training smoke test.
- All 73 frozen source hashes still match. Training source was not changed by the later benchmark guard modification.
- Separate 128-update pilot is diagnostic-only and has a persisted passed gate. The launch script starts fresh training independently of that pilot.
- Frozen AMASS partition validates against the cache manifest: 10,682 training / 818 development clips; all 100 fixed probe paths match the reserved development probes in every epoch. All 100 probe file hashes were rechecked against the manifest. All ten AMASS report aggregates were independently recalculated from individual probe values.
- Every epoch records exactly **300,053 samples from each dataset**. Balanced sampling cycles through windows; this is not a claim that every AMASS window was visited each epoch.
- 100STYLE protocol is `all100` with no unseen style classes. `development/mse` is **100STYLE-only**, not a combined dataset metric.

| Epoch | 100STYLE train MSE | AMASS train MSE | 100STYLE development MSE | AMASS development MSE |
|---|---:|---:|---:|---:|
| 1 | 0.016681 | 0.018569 | 0.008210 | 0.009185 |
| 2 | 0.007232 | 0.009211 | 0.006259 | 0.007267 |
| 3 | 0.006079 | 0.008062 | 0.005366 | 0.006443 |
| 4 | 0.005491 | 0.007459 | 0.004958 | 0.006186 |
| 5 | 0.005107 | 0.007085 | 0.004609 | 0.005934 |
| 6 | 0.004823 | 0.006815 | 0.004450 | 0.005777 |
| 7 | 0.004600 | 0.006602 | 0.004154 | 0.005629 |
| 8 | 0.004426 | 0.006430 | 0.004080 | 0.005364 |
| 9 | 0.004287 | 0.006306 | 0.003997 | 0.005650 |
| 10 | 0.004164 | 0.006150 | 0.003901 | 0.005338 |

AMASS development improves about 42% from epoch 1 to 10; 100STYLE development improves about 52%. AMASS is nearly flat from epoch 8 (0.005364) to 10 (0.005338), with an epoch-9 increase; more training is not a guarantee of further generalization. HDM05 remains the highest-error collection (0.010175 at epoch 10). These are fixed-seed denoising diagnostics, not free-rollout, style-classification, or physics scores. Folder grouping does not establish biological-person independence across collections. Transitions has no development group.

## Findings in loop work since the prior audit

1. **High severity — invalid benchmark population labels.** Commit `7e05cae` changed the checkpoint holdout check to skip mismatch detection when `holdout_styles` is empty. Evaluation job **13657734** then evaluated the all100 checkpoint using `experiments/lr_refinement/manifest_carc.json`, a legacy 100STYLE manifest whose Aeroplane/Dinosaur group is labeled `heldout`. Neither group is AMASS; both styles are trained by all100. Among 256 denoising windows, 192 are from training clips, 32 development, and 32 test. Six of eight rollout references are training clips and two are test clips. Thus neither aggregate is a clean held-out estimate. The already inspected test cases cannot be treated as an untouched final test for later model selection.
2. **High severity — inaccurate scientific narrative.** The raw report is real, its checkpoint hash matches, all 96 rollout files exist remotely, and recomputing summaries from raw denoising rows/rollout records reproduces it exactly. But documentation relabeled 100STYLE as AMASS and supplied several numbers absent from those aggregates. For the legacy `heldout`/matched group, actual no-history matched/swapped MSE is **0.005925 / 0.041579**, not 0.00329 / 0.00473; pose-window error at 1/3/10 seconds is **0.036487 / 0.052219 / 0.052369 m**, not 0.0163 / 0.0357 / 0.0906; ankle contact fraction is **0.546126**, not 0.6773. Matched/swapped history MSE **0.002801 / 0.004076** is supported only as a mixed-split 100STYLE conditioning diagnostic.
3. **Metric interpretation was overstated.** `pose_mean_error` compares temporal mean poses in the body frame; it is not frame-aligned pose tracking accuracy. Timestamp metrics compare one-second mean poses against the reference mean. Position drift is a mean command-path discrepancy, not endpoint drift. Contact fraction uses a reference-relative height threshold, not validated gait events. Sliding proxies of 0.44–0.59 m/s do not establish good foot contact. Finite trajectories and conditioning sensitivity do not prove natural motion, robust style retention, physical stability, or paper-equivalent performance. This audit does not claim fresh visual validation.
4. **Medium severity — stale completion/provenance state.** Ten epochs of a 100-epoch config is not a completed full-schedule joint run. The older all100-only milestone is separate. Supervisor context contains the wrong job ID and unsupported claims. Its HUMAN state should remain pending; do not carry that context into unattended continuation unchanged.
5. **Infrastructure improvements are useful but incomplete for training.** Repeated evaluation filesystem failures were resolved by moving log/output/checkpoint reads to NFS. Training still uses scratch paths. Before multi-day continuation, pin the verified checkpoint and source/protocol identities, use reliable output/log storage, preserve epoch checkpoints, and preflight the actual compute-node paths. The current training launcher still limits each invocation to ten epochs. No new scientific configuration or automatic continuation was approved in this audit.

## Recommendation before a long continuation

Retain the epoch-10 checkpoint; there is no evidence here requiring a restart from fresh weights. Restore strict benchmark split validation (with a regression test) or implement an explicit protocol-aware diagnostic mode that cannot label all100 styles as unseen. Future development evaluation should use the actual frozen 100STYLE development split and AMASS development probes. A genuine AMASS rollout evaluation remains unperformed. Do not select hyperparameters from the legacy mixed/test benchmark.

Then prepare a bounded resume from epoch 11 with unchanged data, partition, model, objective, optimizer and RNG state, reliable cluster storage, periodic preserved checkpoints, and explicit review intervals. Full training submission remains deferred to the user. No evaluator code or remote files were modified by this audit.

Validation: **27 focused tests passed** (AMASS protocol, cross-dataset training, benchmark); one expected synthetic-fixture foot-contact warning. The unchanged trainer's full suite previously passed 407 tests / 3 skipped. Audit evidence is in [amass_partition_v3_audit_evidence.json](amass_partition_v3_audit_evidence.json); read-only inspection scripts and raw receipts are under `runs/carc/partition_v3_audit/`. Raw historical evaluation artifacts remain preserved.
