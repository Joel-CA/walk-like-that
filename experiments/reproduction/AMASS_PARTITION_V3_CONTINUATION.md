# Partition-v3 continuation, epochs 11–20

The user authorized proceeding with the [audit recommendations](AMASS_PARTITION_V3_AUDIT.md) on 2026-11-01 Pacific. This continuation resumes the verified joint 100STYLE + AMASS checkpoint for ten more epochs, then stops for development review. It does not automatically chain later jobs or restart the agent supervisor.

## Frozen scientific settings

- Resume epoch-10 checkpoint SHA256 `cc0c022001ae90789fb31d7dc08c2a946b75884f67d622046d298f59cc618aff` (187,540 updates); restore model, Adam optimizer and saved RNG states.
- Preserve candidate-v1 configuration, 100-epoch total schedule, all100 100STYLE protocol, 10,682/818 AMASS source-folder split, 100 fixed development probes, balanced sampling, stride 10 and seed 42.
- AMASS partition identity `5996048c4cb735d8393279a469877f70b9381f35bf4ee08f98d68e2fbd85614b`; AMASS manifest SHA256 `714deeaf8d96c47108aeab13063eef36fe1baa9ace43a448c78f3d459d3c7ae3`.
- No learning-rate or objective changes and no selection using the invalid mixed/test benchmark.

## Storage and execution

New NFS root: `$REMOTE_REPO/runs/partition_v3_resume_e11_20_20261101`.

Source snapshot, AMASS cache, checkpoint reads, epoch checkpoints, previews, logs and metrics use NFS. The existing 100STYLE pickle and Python environment are already on NFS. Original scratch cache and first ten-epoch outputs remain untouched. Cache copies are checked against every manifest SHA256 before submission and again on the allocated GPU node. Preflight checks CUDA, source and checkpoint identity, epoch/step, partition identity and an exclusive output receipt before training.

The job requests one V100, four CPUs, 32 GB RAM and 24 hours. The prior ten epochs took about 12.5 hours; this is an estimate, not a runtime guarantee. The trainer caps this invocation at epoch 20 and preserves `epoch_0010.pt` plus each newly completed epoch. `latest.pt` uses the existing temporary-file/rename save. A timeout requires reconciliation and an explicitly prepared resume, not a blind rerun of this launch.

Source archive SHA256: `be71aa204c5961afe38b5c534aade3c1e6c374ea9e467f91783b7d4bdbd507da`. Launch metadata and source hashes are frozen beside the code; local receipts are under `runs/carc/partition_v3_resume/`.

## Evaluation safeguards and review

The legacy benchmark now strictly rejects differing checkpoint holdout sets, including an empty all100 set versus legacy heldouts. Its Slurm entry point requires an explicit compatible manifest. Joint training uses only its frozen 100STYLE development clips and AMASS development probes for epoch diagnostics; the inappropriate benchmark is not scheduled.

Review after epoch 20: verify checkpoint and all ten reports, source sample balance, finite metrics, per-collection AMASS trends (especially HDM05), 100STYLE trends, and development preview quality. AMASS denoising plateaued between epochs 8–10, so report any regression without claiming that training loss proves generalization. Long-horizon AMASS rollout and physical-quality claims remain unvalidated. No automatic selection or hyperparameter adjustment occurs.

Validation: **408 tests passed / 3 skipped**; shell syntax and diff checks passed. Regression coverage includes the all100 split rejection and complete joint-training resume with optimizer-step progression, partition preservation, invocation bounds and per-epoch checkpoints.

Submission: cluster job **13663042**, source commit `d0c23d9`. All **11,500** copied AMASS files passed checksum verification (1,337,173,159 payload bytes). Frozen source/launch hash-manifest SHA256: `44ff21a5ff0c397f4bac5eff9ff67d157ac276e808ea3cf442c6f50fa88c3045`. No subsequent job is chained.
