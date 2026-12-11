# Bounded external scoring wrapper

2026-10-26 UTC. [Implementation](../../scripts/slurm/reproduction_scoring.py), [tests](../../tests/test_reproduction_scoring.py). Integrates the [coverage guard](SCORING_GUARD_V1.md) without modifying the 95-file frozen scientific snapshot. No final evaluation has run.

`execute(plan, attempt, seconds)` exclusively creates an attempt directory, retains failures, and executes prepare, single scoring, transition scoring and final verification in separate sequential processes. One shared deadline covers every process, including validation and hashing; timeout/interruption kills the active process group. The caller supplies remaining allocation time minus its shutdown reserve, at most 28,740 seconds. CPU thread limits are four, OpenBLAS one, and CUDA is hidden. No submissions or retries occur.

Each fresh process verifies frozen source and input hashes before importing scientific modules from the snapshot. Preparation requires full guard coverage and creates exclusive flat symlink views. Each later stage checks the views' exact entries, targets and bytes. Final verification repeats the original shard guard, compares its index with the preparation index, and checks every expected single style, all three trajectory targets, contact clip coverage, defined-sliding counts, required finite metrics and every transition pair/count. Undefined sliding values remain null. Per-case transition results, including latency and accuracy, are retained in `transition_cases.jsonl` without introducing new aggregate definitions.

`result.json` starts with `complete=false`. Only successful final verification permits `complete=true`; `verified.json` pins the score, case-result and index artifact hashes. Failed or interrupted attempts remain inspectable and cannot be reused. A verified stage artifact alone is not a successful attempt: consumers must require completed `result.json` and verify its referenced digest and artifact digests.

## Plan contract and remaining launch gates

The plan is supplied by trusted orchestration, not inferred from current files. Paths must be absolute and identities must come from the approved receipts:

- `snapshot` and `source_files`: isolated scientific root and complete frozen source hash map.
- `inputs`: `schedule`, `data`, `classifier`, `classifier_acceptance`, `skeleton`, each with `path` and file `sha256`. Skeleton is an NPZ containing `parents`, `joint_names`, `offsets`, derived from the verified common Neutral history reference used by generation.
- `provenance`: approved checkpoint/classifier/schedule/data-protocol digests, as required by the guard. Schedule identity uses the existing canonical JSON hash, distinct from its file hash.
- `shards`: output `root`, durable generation `inventory` path and `inventory_sha256` for every completed shard.

The caller must verify approval, the concrete plan and wrapper bundle, scheduler allocation, dataset/skeleton derivation, and completed immutable shard ownership before calling. Symlink views and repeated hashing detect persistent changes; they do not lock files or exclude a writer that changes and restores bytes between checks. Serial orchestration must prohibit generation writers during scoring. This module does not by itself certify Slurm resources or authorize compute.

Validation: **73 targeted tests passed**, including existing guard/protocol/metric regressions. Fresh subprocess integration verifies all 95 frozen source hashes and invokes the actual frozen transition scorer on a complete two-style synthetic fixture; final verification retains ten case results. Tampered payloads/views and incomplete score coverage cannot produce completion verification. Tests cover stage ordering, no stages after failure, exclusive attempts, budget bounds and actual child timeout cleanup. Synthetic single-score fixtures exercise coverage checks; the accepted classifier's real single scoring remains evidenced by the earlier pilot resource audit, not by a full 100-style execution here.

Next: prepare/test the serial generation and scoring allocation orchestrator and pin its concrete plan/bundle. Fresh queue, receipts, provenance, storage and resource checks remain mandatory before any launch. Approved ceilings and all scientific assumptions are unchanged.
