# Proposed bounded output writer — 100 GiB

**Current authorization (2026-10-26 17:38:37 UTC):** the user waived dedicated quota, bounded backing and formal confinement requirements for this evaluation. Ordinary directory writes with the existing 100 GiB software checks are authorized. Historical hard-enforcement blockers below are superseded by the [software-only authorization and remaining prelaunch checklist](FULL_EVALUATION_DECISION_V1.md#software-only-storage-authorization--2026-10-26-utc). The admission ledger remains standalone; no hard-cap guarantee is claimed.

2026-10-26 UTC. **Pure admission ledger implemented locally; backend design is not implemented or certified. Evaluation remains gated.** This is a mechanical storage proposal under the [approved ceiling](FULL_EVALUATION_DECISION_V1.md), not a scientific protocol amendment. Frozen generation/scoring code, case coverage, model inputs, seeds, precision and compute budgets remain unchanged. No new training, evaluation, site mutation or administrator communication is authorized by this document.

## Why interception is necessary

The [writer inspection](STORAGE_SITE_INSPECTION_V1.md) found direct NPZ/JSON output, unbounded logs, and failure writes after watchdog teardown. Rechecked source: `reproduction_generate.py:48–75`, `demo.py:20–26`, `reproduction_pilot.py:25–31,65–91`, `reproduction_scoring.py:110–177`, `reproduction_runtime.py:120–138`, and `reproduction_serial.py:99–109` under their existing evaluation/cluster directories. Compression estimates and termination latency cannot prove a bound. `RLIMIT_FSIZE` alone limits individual files, not their aggregate. Python monkey-patching would miss native and descendant writers.

Proposed mechanism: an external filesystem broker admits every mutation before it reaches storage, with an independently fixed-capacity backing store. A confined launcher makes that filesystem the only writable persistent namespace for workers. A FUSE-based implementation is a candidate, **not an established cluster capability**. If writable-path confinement, broker mount support or a bounded backing store cannot be demonstrated, stop implementation integration and return to an isolated site-enforced quota. Do not substitute watchdog polling.

## Budget and accounting contract

All ten generation attempts and the scoring attempt share one persistent budget; it is never reset per allocation. Retained failures, partial files and old records remain charged. Proposed mechanical partitions:

| Pool | Ceiling | Purpose |
| --- | ---: | --- |
| Ordinary logical entries | 96 GiB | Payloads, manifests, reports, logs, temporary/cache files, symlinks and directory charges |
| Protected logical control entries | 1 GiB | Preallocated failure/result slots and broker recovery ledger; inaccessible to workers |
| Physical backing store | 98 GiB | Contains both pools above, including its internal metadata/journal; this is not an additional copy of payloads |
| External envelope | 1 GiB | All bootstrap/submission receipts, bounded service diagnostics and backing-file host metadata |
| Unassigned margin | 1 GiB | Remains unused; not available for normal writes |

One GiB is 1,073,741,824 bytes. Physical use must be bounded by 98 + 1 = 99 GiB; logical entry charges inside the broker plus the external envelope must be bounded by 96 + 1 + 1 = 98 GiB, both below 100 GiB. No sparse-file or compression assumption bridges these two metrics. No double counting of the backing image as an additional scientific artifact: report physical backing usage and exposed-tree logical usage separately. Existing `StorageBudget` remains a diagnostic over the exposed tree; it cannot establish this contract by itself.

The backend must use a fixed maximum backing extent and forbid growth, sidecar journals, spill files and external copies. Its internal metadata must fit inside the same extent. Host allocation rounding and host metadata must be included in the external envelope with a demonstrated bound. A nominal image size alone is insufficient evidence. Do not claim this design controls undocumented remote filesystem replication or provider-internal storage; preserve the current experiment file-size/allocated-block scope. Backend selection and exact units/rounding are unresolved integration gates.

## Admission and durability

Use one serialized authority with a durable ledger, an exclusive root identity and a monotonically latched exhausted/failed state. Before acknowledging any write, reserve its maximum resulting logical extent plus required metadata charge. For append and concurrent writers, reserve using the broker's current inode state under the same lock. Reserve before allocation; deny the request without forwarding it if either pool lacks space. The backing store independently prevents physical growth even if a ledger defect occurs.

Cover create, write/pwrite, truncate, fallocate, directory and symlink creation, rename/replace, metadata changes, and open-but-unlinked files. Deny unsupported mutation operations, hard links, reflinks, device nodes, external links and writable mappings until their accounting is implemented and tested. Disable writeback modes that can acknowledge unreserved dirty writes. Internal regular-file symlinks used by scoring remain supported. Rename is atomic and does not release the old inode's charge until all references are gone. A temporary JSON and its destination are both charged while they coexist. Never refund a failed/partial write until actual retained extent is known; pessimistic retained reservations are safe.

Apply finite inode/path/metadata limits as well as byte limits. Derive their concrete values from the pinned case schedule and inventory structure before integration; do not guess a smaller case count. Broker restart must reconcile durable reservations and actual extents before accepting writes, and fail closed on ambiguity or corruption. No automatic scientific retry follows a storage failure. Ledger/checkpoint writes consume protected slots and must themselves use bounded, crash-recoverable storage. Full backing-store exhaustion may prevent new evidence: preallocated emergency slots and an existing running receipt must make that state distinguishable from completion.

## Route every writer

| Source | Required route / behavior |
| --- | --- |
| Generation NPZ and case JSON | Unchanged paths inside the mounted budget namespace; byte-identical successful outputs |
| Verification/audit/scoring records and views | Same namespace, including inventories, index, JSONL and atomic temporary files |
| Child stdout/stderr | Bounded collectors in the external wrapper; proposed 16 MiB per stream, all charged to ordinary pool. Overflow latches failure and terminates the stage; never silently marks a truncated run complete |
| Python/native temporary and cache writes | Private writable namespace with TMPDIR/TMP/TEMP, XDG cache, plotting and framework cache paths routed inside the ordinary pool; environment variables alone are not confinement |
| Wrapper result/events/timing | Ordinary bounded records while healthy; privileged preallocated fixed-size failure slot after a breach. Bound error strings and event count; no recursive logging on write failure |
| Broker journal and diagnostics | Protected control pool or explicitly bounded external envelope; no ambient service logs |
| Slurm stdout/stderr and bootstrap | Replace the current ordinary `--output=<root>/...log` integration with `/dev/null` scheduler streams and explicitly bounded bootstrap capture established before application startup; retain a running intent receipt before submission. Scheduler-created user files outside the envelope are forbidden |
| Copies, exports and staging | Immutable existing inputs stay read-only outside. New staging files, receipts and retrieved/exported output copies consume the aggregate budget; no unaccounted duplicate payload downloads |

The trusted launcher must deny persistent writes outside these routes, including inherited writable file descriptors and writable home/snapshot mounts. Required runtime device access must not expose alternate persistent file paths. It must validate mount/root identities and read-only inputs before every stage. Service death or unmount must leave an unwritable underlying directory, not a fallback ordinary output directory. Queue reconciliation must establish that previous writers and their broker have stopped before remount/restart. A worker cannot access backing files or control slots directly. Scope includes scheduler-side writers that do not inherit the worker namespace; their output routing must be validated independently.

Preallocate at most 64 emergency slots of 64 KiB each (4 MiB total within the control pool), mapping slots to pinned allocation/stage IDs before launch. Each contains bounded status, stage, job ID, last accepted ledger sequence and error category, with version/checksum and crash-safe dual records inside its slot. No arbitrary traceback or payload enters a slot. This records failure without depending on ordinary free space. Abrupt machine loss can leave an incomplete running slot; reconcile it, never infer success.

## Proposed implementation boundary and validation gates

Add external `scripts/slurm/reproduction_bounded_writer.py` for the admission ledger and bounded record API, with focused tests. A separate backend/launcher adapter supplies actual filesystem mediation and confinement. Update the external pilot/scoring subprocess helpers to bounded collectors; update runtime cleanup to use emergency slots; update serial command construction and bundle manifests for explicit scheduler routing. Do not edit frozen scientific sources. Only the pure ledger now exists; backend, bounded record API and wrapper integration remain proposed edits.

1. First implement a pure accounting state machine and tests: concurrent reservations, partial writes, sparse extents, overwrite/append/truncate, temp replacement, unlink with open handles, protected-pool isolation, restart ambiguity, and overflow arithmetic. Passing these tests does not certify interception.
2. Inspect cluster support read-only for the chosen mount, fixed backing and confinement primitives. If unavailable, prepare the site-cap handoff; no privileged changes or evaluation submissions as probes.
3. Exercise the real backend in an isolated small fixture (at most 64 MiB backing, no GPU): log floods, native writes, forks, writable-map denial, path escape, hard links, storage denial, daemon crash and full-disk failure records. Verify logical and physical bounds during failure, not just after termination. Site fixture creation needs a concrete bounded plan before execution.
4. Compare successful fixture NPZ/JSON hashes with identical unmediated inputs; verify scoring symlinks and atomic records. Confirm all eleven allocation definitions share the retained ledger and validate Slurm routing separately. Never suppress an unsupported syscall and continue scientifically.
5. Pin actual roots/backend versions/configuration/hash manifest, prove all byte/inode/metadata budgets and enforcement semantics, and perform fresh queue/receipts/partial-output reconciliation. Only then can this replace the missing hard-cap gate; all scientific approvals and other launch gates still apply.

## Local ledger checkpoint — 2026-10-26

Implemented `scripts/slurm/reproduction_bounded_writer.py` with targeted tests in `tests/test_reproduction_bounded_writer.py`. One lock serializes inode charges and append reservations; full sparse extents are charged before admission. Failed/partial writes retain reservations, verified quiescent shrink can refund them, and unlink/replacement retains open or pending inodes. Capacity denial latches ordinary admissions. Control capability checks and independent per-pool entry/pending limits preserve control capacity. Integer validation rejects overflow; zero-length writes do not extend files.

The API is for a trusted broker, not direct worker access. Caller-supplied inode IDs and confirmed backend outcomes are assumptions. Namespace atomicity, path/metadata bounds, filesystem mediation, persistence and crash recovery are not implemented. `fresh=False` rejects restart; diagnostic snapshots cannot restore state. A backend must never attach a fresh empty ledger to retained output. All fixture capacities/metadata charges are explicit test inputs, not approved production bounds. The fixed metadata charge does not yet prove real backend metadata or memory costs; backend integration must derive these bounds. No bounded record API or protected on-disk emergency slots exist yet.

Validation: 23 pure-ledger tests plus 55 existing storage/serial tests passed (78 total). No scientific sources, remote state or jobs changed. Next bounded action: inspect cluster mount, fixed-backing and confinement capabilities read-only, using the design's fallback to isolated site enforcement if unavailable. Backend feasibility and end-to-end enforcement remain explicitly unresolved.
