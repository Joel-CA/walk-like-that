# Frozen pilot payload audit — 2026-10-26

Pilot **13450530** produced six independently inspected payloads: Aeroplane for 1,200 seconds and five Aeroplane→Akimbo transitions of ten seconds each. All checks passed. This is an artifact-integrity and trace audit, not published-score reproduction or full evaluation coverage.

The read-only retrieval contained **12 files, 50,609,034 bytes**. Every NPZ/report SHA-256 and size matched the previously retrieved, hash-verified runtime inventory. Reports match the six frozen schedule cases, references, seeds, checkpoint, classifier and data/schedule identities. NPZ loading disabled pickle; all numeric arrays are finite. Single features are `(36000, 348)` and transition features `(300, 348)` at 30 FPS.

The audit independently integrated corrected commands and transformed local conditions into world coordinates. Original commands exactly match frozen PCG64 regeneration; all call strides match frozen overlap, command-change and switch rules. The single case contains 2,340 calls; each transition contains 20 calls. Maximum absolute residuals were **1.84e-7** for local conditions and **3.81e-6** for committed world conditions, below the 2e-5 absolute tolerance. Call anchors match preceding generated root positions. All transitions have an explicit call boundary and recorded label change at frame **150 (5 seconds)**.

Transition summaries were independently recomputed from the 18 recorded post-switch classifier labels per case. All five contain a destination-label hit; first-hit latencies are 0.5333, 0.8, 1.3333, 1.0667 and 0.8 seconds. These observations cover one ordered pair only. Classifier inference was not rerun from weights, and recorded style labels do not independently prove latent values. No motion-quality or author-equivalence conclusion follows.

Executable audit: [validate_pilot_payloads_v1.py](validate_pilot_payloads_v1.py). From repository root, with the retained local payloads:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/walk-mpl \
  .envs/walk-like-that/bin/python experiments/reproduction/validate_pilot_payloads_v1.py
```

Local evidence: `runs/carc/reproduction_budget_pilot_v1/payload_validation/{inventory.json,result.json,payloads.tar,outputs/}`. Raw payloads are intentionally excluded from Git. The audit checks imported scientific source identities against the frozen pilot plan and reads the preserved snapshot schedule/protocol.

Next prerequisite: frozen scoring coverage/memory audit. Tested external orchestration and fresh provenance/resource/storage/queue/receipt checks still precede the approved full evaluation. No jobs were submitted during this action.
