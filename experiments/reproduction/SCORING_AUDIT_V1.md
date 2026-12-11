# Frozen scoring coverage and resource audit

2026-10-26 UTC. Scope: the approved epoch100 all100 evaluation, using the pilot's unchanged 95-file scientific snapshot. No training, generation, cluster access or scientific modification in this audit. **The metrics are available and local memory evidence supports the 32GB allocation; final scoring still requires a tested external coverage/provenance guard.** This is not a full-scale cluster runtime certification or a paper-fidelity conclusion.

## Evidence and executable check

[Resource probe](audit_scoring_v1.py) verifies all 95 source hashes against `runs/carc/reproduction_budget_pilot_v1/pilot_plan.json`, imports the isolated snapshot, and runs its scorer with the accepted classifier, local dataset alias and previously validated pilot payloads. Dataset and classifier acceptance checks passed. Run from repository root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MPLCONFIGDIR=/tmp/walk-mpl timeout 180 \
  .envs/walk-like-that/bin/python experiments/reproduction/audit_scoring_v1.py
```

Measured on this local host with four PyTorch threads and one OpenBLAS thread:

| Observation | Result |
| --- | ---: |
| Full real test feature extraction plus one continuous 20-minute single-style score | 38.417 seconds |
| Five transition reports, including complete expected-case map construction | 0.106 seconds |
| Process peak RSS, including scoring and full expected-case dictionary | 1,450,820 KiB (1.384 GiB) |
| Real classifier test windows across 100 styles | 32,172 |
| Generated classifier windows in one single case | 4,500 |
| Retained generated latents for all 100 styles, float32 | 230,400,000 bytes (219.7 MiB) |
| One generated window tensor, 36,000 × 348 float32 values | 50,112,000 bytes (47.8 MiB) |
| Full 49,500-case expected dictionary, recursive unique Python object sizes | 26,802,858 bytes (25.6 MiB) |

Exact results: `runs/carc/reproduction_budget_pilot_v1/scoring_audit/result.json`; diagnostic scores: adjacent `pilot_scores.json`. The one-style output is deliberately **not** a final macro score. Transition aggregation correctly returns 5/49,500, `complete=false`, and null overall success rate. No classifier tuning or quality-based selection occurred.

Targeted checks: **16 passed in 3.79s** across `tests/test_reproduction_metrics.py`, `tests/test_reproduction_protocol.py` and `tests/test_classifier_validation.py`. The three test files and eight directly audited scoring modules match the frozen hashes. These checks cover metric behavior, schedule/transition semantics and classifier provenance; they do not test an external full-evaluation launcher that does not yet exist.

## Coverage correspondence and required guards

| Frozen behavior | Full-evaluation requirement |
| --- | --- |
| `evaluate.evaluate` computes test-reference FID and style accuracy, eight-frame heading-normalized windows; accumulates per-style features | Exactly 100 expected singles, each 36,000 frames, one per scheduled style. The helper accepts subsets, skips unknown styles and can combine multiple clips; it does **not** establish complete coverage. |
| Three trajectory targets: feedback `desired`, latest-call `conditioned`, original `command_trajectory` | Require all three finite, frame-aligned traces in every single. The helper can omit optional targets, so inspect coverage fields before final reporting. |
| Explicit joint-centre contact/sliding proxy, pooled contact transitions, undefined-contact counts | Preserve nulls and full-style coverage. These remain the accepted provisional ankle/foot proxy, not verified heels. |
| `summarize_transitions` checks expected case identity, duplicate IDs, schedule/classifier hashes, rollout digest and recomputed transition result | Exactly 49,500 cases, five per ordered pair. Its complete success rate then equals a macro over equally represented pairs. Missing pairs are identified through `missing_cases`, not empty per-pair entries. |
| Transition case reports include first-success latency and post-switch accuracy; aggregate helper outputs success rates only | Preserve and expose the existing per-case latency/accuracy fields. Do not invent a new aggregate latency definition or treat failed-transition null latency as zero. |
| Transition helper rejects multiple checkpoints but accepts one arbitrary checkpoint and does not check `data_protocol_sha256`; single helper does not read case JSON | External guard must compare **both kinds** against the exact approved checkpoint, data protocol, schedule and classifier, rather than merely requiring mutual consistency. |
| Helpers glob a flat directory, with no complete inventory/shape guard | Build an exclusive verified index/symlink view over ten shards. Reject missing, duplicate, extra or mismatched NPZ/report cases; verify hashes, exact schedule identities, style/FPS/skeleton/parents, finite required arrays and frame counts. Require 18 post-switch labels in range per transition and the recorded switch at frame150. |

The guard is routine enforcement of the already approved protocol, not a new scientific choice. Keep scientific sources frozen and implement it externally with targeted positive and rejection tests. Require guards to pass before invoking scorers and again before labelling any summary complete. The pilot payload audit already demonstrates the relevant shape/trace checks for six cases; it is not full-run coverage.

## Memory and allocation assessment

The validated path loads the dataset once, extracts real features in batches of 256, and reads generated files one at a time. It retains 128-dimensional generated latents, not every full rollout. The unbatched generated-classifier call is 4,500 windows for one single case; no computation graph is retained (`torch.no_grad`). FID operates on 128-dimensional covariance matrices per style. Transition aggregation retains JSON reports and the expected map, while hashing NPZ files without loading their arrays.

The measured local peak and known retained arrays leave substantial headroom below 32GB; no evidence here requires a memory-budget revision. The full transition report dictionary, Python allocator overhead, library workspaces and cluster environment are not measured full-scale. Do not confuse array bytes or Python object sizing with a strict peak-RSS upper bound. Run single and transition scoring sequentially as separate processes, record Slurm MaxRSS and elapsed time, and retain the approved four-CPU/32GB/eight-hour ceiling with no automatic retry. Pin thread limits in the external wrapper.

Local timings support feasibility but do not establish cluster throughput, especially hashing approximately 20GB across 49,500 transition files and traversing shared storage. No eight-hour completion guarantee follows. The unchanged resource budget remains the hard limit; failure or budget exhaustion requires review, not silent coverage reduction or another allocation.

Next: implement and test the external coverage/scoring and serial orchestration wrapper. Fresh provenance/resource/storage/queue/receipt reconciliation remains mandatory before launch. This audit introduces no new scientific assumptions and does not authorize physics, seeds, ablations or additional training.
