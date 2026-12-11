# cluster storage capability inspection

**Current authorization (2026-10-26 17:38:37 UTC):** the user waived dedicated quota, bounded backing and formal confinement requirements for this evaluation. Ordinary directory writes with the existing 100 GiB software checks are authorized. Historical hard-enforcement blockers below are superseded by the [software-only authorization and remaining prelaunch checklist](FULL_EVALUATION_DECISION_V1.md#software-only-storage-authorization--2026-10-26-utc). The admission ledger remains standalone; no hard-cap guarantee is claimed.

Read-only observations on 2026-10-26 UTC from `<cluster-login-node>`, authenticated as `cluster-user` through <cluster-ssh-ip>. No jobs, quota changes, directories or files were created remotely. No scientific protocol changes. The [full evaluation](FULL_EVALUATION_DECISION_V1.md) now has a 100 GiB additional-output ceiling following the storage-budget amendment; all launch gates remain. Observations and the original 50 GiB handoff below are historical.

## Observations

- `$REMOTE_REPO` is on NFS4, mounted from `<nfs-mount>`. `df -hT` reported 222T total, 131T used and 92T available. These are filesystem capacities, not user or experiment quotas.
- `quota -vs` exited 1, reporting connection refused for the `/apps` quota service (`<quota-service>`). It printed no usable home quota. This does not prove home quota is absent or unrestricted.
- `lfs quota -u cluster-user $REMOTE_REPO` exited 19 because home is not Lustre.
- `/scratch1` is Lustre (`<lustre-mount>`); `$CLUSTER_SCRATCH` exists. Its mount reports `rw,checksum,flock,nouser_xattr,lruresize,lazystatfs,nouser_fid2path,verbose,encrypt`.
- `lfs`, `quota` and `xfs_quota` executables are available. `lfs help project` advertises listing and setting project IDs/inheritance. `lfs help setquota` advertises project quotas with `-p` and hard block limits with `-B`. Installed command syntax does not establish server support, enabled enforcement, user authority or a dedicated project ID.
- User UID is <uid>; groups include `cluster-user`, `<allocation-group>` and `<cluster-account>`. No quota scope or allocation entitlement was inferred from membership.

## Limits and next bounded action

Three SSH attempts were used, counting the initial sandbox-only system-config permissions failure. Approved escalation allowed both subsequent read-only checks; each had a 45-second process limit and inner quota/help timeouts. No further remote probes were made this action. Queue and receipts were not refreshed because this was capability hpc-login, not launch reconciliation.

Next inspect `lfs quota -u cluster-user /scratch1`, `lfs quota -g <cluster-account> /scratch1`, and read-only `lfs project -d $CLUSTER_SCRATCH`, with bounded timeouts. An existing project ID can then inform a project quota query. Do not run `setquota` or change project attributes as a probe. Neither generic Lustre support nor a large user/group quota demonstrates an isolated 50 GiB cap.

If dedicated enforcement cannot be established, investigate a mechanically justified write-growth reserve covering all writers, scan/termination delays and retained failure records, or prepare a concrete site-administrator requirement. No administrator communication is authorized by this inspection. Do not treat the periodic watchdog as a hard cap or silently relax the approved budget. Concrete root/writer routing, pinned bundle/site integration and fresh prelaunch reconciliation remain required.

Validation was inspection only; no implementation changed and no tests were rerun. Prior recorded 210 passing tests concern the watchdog/runtime and do not certify live quota enforcement.

## Scratch quota follow-up — 2026-10-26 UTC

Two bounded read-only SSH connections through <cluster-ssh-ip> succeeded using approved escalation; the first reported `<cluster-login-node>`. Each connection had a 45-second process timeout and each remote query a 10-second timeout. No remote mutation or scheduler operation occurred.

| Scope | Used KiB | Soft limit KiB | Hard limit KiB | Files used | Soft / hard file limits |
| --- | ---: | ---: | ---: | ---: | --- |
| User cluster-user (<uid>) | 4,029,071 | 10,485,760,000 | 10,590,617,600 | 35 | 20,000,000 / 20,002,000 |
| Group <cluster-account> (<project-gid>) | 3,965,846,958 | 0 | 0 | 2,056 | 0 / 0 |
| Project 0 | 475,856,945,522 | 0 | 0 | 55,403,263 | 0 / 0 |

User and group queries reported default block/file quota settings. Zero quota/limit fields do not supply a bounded allowance. User hard block limit is 10,100 GiB, far above the approved 50 GiB experiment ceiling; this is a user-wide allowance, not an isolated experiment cap.

`lfs project -d $CLUSTER_SCRATCH` returned `0 - $CLUSTER_SCRATCH`: project ID 0 with inheritance unset. `stat` returned UID <uid>, GID <gid> and mode 700. The inspected allocation group (GID <project-gid>) is not the directory's owning group. Project 0 accounting is not scoped to this directory and must not be used as an experiment inventory. No dedicated project ID, project-quota administration privilege, or enforced experiment cap was established. The help output only reconfirmed available command syntax; no setting command was executed.

Next bounded action: inspect concrete output writers and runtime termination behavior to determine whether a conservative write-growth reserve can be proven within the existing 50 GiB ceiling. Include verification/generation/audit/scoring, logs, temporary files and retained failure evidence. If finite bounds cannot be established, prepare a concrete dedicated-quota requirement rather than claim the watchdog enforces the ceiling. Do not lower a shared user/group/project quota as a probe. Dedicated site enforcement remains an alternative requiring an isolated scope and verified authority. Existing scientific approvals and all other prelaunch gates remain unchanged.

Documentation-only validation: reviewed quota values and directory attributes; no tests rerun, because no implementation changed.


## Writer and termination inspection — 2026-10-26 UTC

**A finite conservative growth reserve has not been established for the current implementation. Do not launch using a lower watchdog threshold alone.** This is a local source inspection, not a new site measurement. The two scientific writer files below match their hashes in the recorded pilot source manifest; no frozen sources changed.

| Writer / control | Inspected evidence | Consequence for a strict cap |
| --- | --- | --- |
| Generation | `walk_like_that/evaluation/reproduction_generate.py:48–75`; `walk_like_that/demo.py:20–26`: serial cases, direct compressed NPZ, then JSON and a case-ID log line | Fixed case counts constrain normal payloads, but measured compression ratios are not maximum encoded sizes. No byte admission control wraps writes. |
| Verification and audit | `scripts/slurm/reproduction_adapters.py:100–147`: exact-file inventory, report reads, payload validation, verification record | Inventories and reports consume additional space; audit happens after generation writes. |
| Scoring | `scripts/slurm/reproduction_scoring.py:110–150`: index, symlink views, summary reports, per-transition JSONL and verification record | Views avoid payload duplication but metadata, reports and index still require explicit byte bounds. |
| Child logs | `scripts/slurm/reproduction_pilot.py:65–91`; `scripts/slurm/reproduction_scoring.py:154–177`: stdout/stderr redirected directly to ordinary files | No enforced maximum log size, including dependency/runtime diagnostics. Normal case-ID logging does not bound stderr. |
| Detection | `scripts/slurm/reproduction_storage.py:31–107`: tree traversal and main-thread Python signal handler, timer rearmed after each scan | Five seconds is the configured timer interval, not a proven upper bound on detection latency. Files can grow after their stat; filesystem calls and signal dispatch lack a demonstrated maximum delay. The deadline is checked between operations. |
| Termination | Pilot helper and scoring stage above: SIGKILL to active child group, then `wait(timeout=5)` | Five seconds bounds the requested wait, not proof all writes have ceased; cleanup only kills the group while the direct child is still alive. No independent check for surviving descendants or outstanding filesystem writes. |
| Final records | `scripts/slurm/reproduction_pilot.py:25–31,84–91`; `scripts/slurm/reproduction_runtime.py:120–138` | Temporary JSON can coexist with old records; timing/events/result writes follow failure, and final runtime result is written after watchdog teardown. Storage errors can prevent durable failure evidence. |

A rate-based reserve would require an enforced maximum aggregate write rate multiplied by a proven worst-case observation-to-quiescence interval, plus bounded in-flight writes, metadata and final-record headroom. Neither factor is established. The 1 GiB `StorageBudget.reserve` is a filesystem free-space check, not headroom below the approved output ceiling. The pilot's 23.407 GiB extrapolation is a planning estimate, not a cap proof. No choice of an arbitrary smaller threshold closes these gaps.

### Concrete site requirement and human handoff

Recommended path: obtain an **isolated, enforced storage scope** for this evaluation from the site owner, without changing shared user/group/project-0 limits. Required evidence before integration:

1. Exact canonical root, filesystem, dedicated quota/project identity, authorized owner and inheritance applying to every new file/subdirectory; no unrelated writers or pre-existing charged data.
2. Verified hard byte/block limit no greater than **53,687,091,200 bytes (50 GiB)**, with documented quota units, allocation rounding, enforcement/overshoot semantics and inode allowance. A reported limit alone is insufficient if effective enforcement can exceed it. Existing logical-versus-allocated accounting must also be reconciled with quota semantics; sparse logical size is not necessarily limited by a block quota.
3. Route all ten retained generation attempts, CPU scoring, scheduler/child logs, temporary/cache files and failure evidence into that scope; immutable inputs remain outside. Account for any additional copies or evidence outside the scope within the same ceiling. Prevent path escape and concurrent writers through concrete ownership/launcher integration.
4. Reserve bounded space for failure records and stop early; validate quota denial and cleanup using a separately authorized small local/site fixture before launch. Do not fill 50 GiB as a probe, change quotas or submit evaluation jobs to test enforcement.

No administrator communication or quota mutation was performed or authorized by this inspection. Human options: **A (recommended)** provide an existing isolated-cap path and enforcement evidence, or arrange site-owner provisioning and supply those details; **B** keep evaluation paused and request a concrete external bounded-writer design for review. Both retain the current scientific protocol, 50 GiB ceiling and zero new compute at this handoff; neither authorizes administrator messages, new allocations, or a budget increase. Option B needs a separately tested mechanical design covering every writer before it could replace a site cap.

Validation: inspected the listed source ranges and verified the two scientific writer hashes against the pilot manifest. Documentation only; no tests rerun, no queue refresh, no remote access or job submissions. Existing approval and all other prelaunch gates remain unchanged.

## Storage-budget amendment — 2026-10-26 UTC

The authorized increase is implemented as a 100 GiB external-wrapper threshold (107,374,182,400 bytes); see the full-evaluation decision amendment. Substitute this ceiling for 50 GiB in the prospective site requirement above. No isolated enforcement or finite write-growth reserve has been established by increasing the number. User-wide quota is not an experiment cap. Next prepare the bounded-writer design; no site mutation, new compute or scientific change is part of this amendment.
