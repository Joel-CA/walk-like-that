# Development-probe integrity audit — 2026-11-04

**PASS: all completed epochs 1–51 use exactly the frozen development clips, excluded from training.** The epoch-51 campaign hold was missing explicit evidence in the reviewer summary, not a detected data leak. This audit resolves that specific concern; it does not establish rollout fidelity or paper-equivalent performance.

## Evidence and scope

Retrieved the actual reports from cluster, including epochs 1–10 from `$CLUSTER_SCRATCH/runs/cross_amass_partition_v3_20261031/train` and 11–51 from `$REMOTE_REPO/runs/partition_v3_resume_e11_20_20261101/train`. Checked **153 reports** (both development reports plus source sampling metrics per epoch), containing **40,800 recorded seed/timestep measurements**. This audits existing measurements; it does not rerun inference.

| Check | Result |
| --- | --- |
| AMASS identity equality | Exactly the same frozen 100 probe clips per epoch, 20 from each of five development collections |
| AMASS training exclusion | All 100 belong to the 818-clip development partition; none belong to the 10,682-clip training partition |
| 100STYLE identity equality | Exactly the frozen 100 development clips per epoch |
| 100STYLE training/test exclusion | Development disjoint from all 610 training clips and 100 test clips |
| Seed/timestep coverage | Exactly seeds 101/202 crossed with timesteps 0/7 for every clip, every epoch |
| Reference/content separation | Reference starts at zero; content starts at the end of the 30–150-frame reference |
| Aggregates | Clip, collection and macro MSE recompute correctly and are finite |
| Sample balance | Exactly 300,053 samples from each source per epoch |
| Fresh remote provenance | Frozen source and input hashes, finite model/optimizer, update count, RNG state and checkpoint binding pass |

AMASS partition validation also checks all cache entries and source-folder split separation. These checks establish clip/folder disjointness, **not verified biological subject independence across collections**. The single-folder Transitions collection remains training-only by the existing protocol. All named 100STYLE styles are trained; reserved clips are not unseen style classes.

Machine-readable [evidence](probe_integrity_20261104.json) includes the full 200 probe identities, expected/observed identity digests for every epoch, protocol hashes and hashes of every audited report. Raw retrieved bytes are retained locally in `runs/probe_integrity_20261104/remote_reports.json` (SHA256 `b59d1062fde8d363522be77131df039234577920a1c8cd51e7e68ed0d40c056d`).

The fresh remote check is retained in `runs/probe_integrity_20261104/fresh_observation.json`. It verifies epochs 11–51 independently of the downloaded reports and all 11,500 cache file hashes. Job **13684105** completed with exit **0:0** after **36h 26m 36s**. Epoch **51** contains **956,454** optimizer updates; checkpoint SHA256:

`080e534e4eced2fb5264304c7dba0f4d80f3906e8bdad625dc938e5786e073d3`

Development MSE from epoch20 to epoch51: 100STYLE **0.003370 → 0.003025** (10.2% lower); AMASS **0.004700 → 0.004463** (5.0% lower). These modest improvements support retaining the authorized fixed schedule, with its existing limitations.

## Controller repair and regression checks

The existing helper already compared exact report identities to the frozen probe lists and validated the AMASS partition. Its returned observation exposed only counts and the broad `development_reports` flag. Added an explicit `development_probe_membership` gate and per-epoch `probe_integrity` evidence, including expected/observed identity hashes and direct partition-disjointness/training-exclusion checks for both datasets. The local controller requires the new gate; the reviewer prompt explains its meaning without forcing approval.

**38 focused tests passed.** Regressions reject substituted training/test clips, duplicate identities, incorrect AMASS collection assignment, overlapping partitions, missing seed/timestep measurements and observations lacking the new membership gate. Existing checkpoint, continuation, quota, and duplicate-submission tests also pass.

The checker is deployed in a new immutable `campaign_controller_v2_probe_integrity/` directory beside the prior controller. The previous controller, frozen training source, data, checkpoints and hyperparameters are preserved. Helper SHA256: `d934e881de63764098433195c51fba52dab0c02b81f2ee46cff891f693d1a72c`. Deployment receipt: `runs/probe_integrity_20261104/deployment.json`.

Reproduce the archived report audit locally:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  .envs/walk-like-that/bin/python scripts/diagnostics/audit_development_probes.py \
  --bundle runs/probe_integrity_20261104/remote_reports.json \
  --plan runs/training_campaign/plan.json --last-epoch 51 \
  --output /tmp/probe_integrity_recheck.json
```

## Handoff

The specific integrity concern is resolved. Returned the campaign to **REVIEW**, preserving the original hold. A fresh checkpoint-bound Codex decision approved unchanged continuation and a 48-hour allocation. The controller submitted **13712985**, covering **epochs 52–82**, and returned to **MONITOR** in tmux session `wlt-training`. [Review, migration hashes and submission receipt](probe_integrity_20261104_continuation.json) preserve the handoff. Existing authorization remains unchanged: 100 total epochs, fixed training settings, fresh review after each segment. No baseline retraining or new scientific experiment was needed to resolve this hold.
