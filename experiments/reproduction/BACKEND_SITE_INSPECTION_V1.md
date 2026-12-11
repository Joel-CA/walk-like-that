# cluster backend and confinement capability inspection

**Current authorization (2026-10-26 17:38:37 UTC):** the user waived dedicated quota, bounded backing and formal confinement requirements for this evaluation. Ordinary directory writes with the existing 100 GiB software checks are authorized. Historical hard-enforcement blockers below are superseded by the [software-only authorization and remaining prelaunch checklist](FULL_EVALUATION_DECISION_V1.md#software-only-storage-authorization--2026-10-26-utc). The admission ledger remains standalone; no hard-cap guarantee is claimed.

2026-10-26 UTC. Read-only login-node inspection; **no functioning bounded backend or confinement has been established**. The authorized ceiling remains 100 GiB (107,374,182,400 bytes). Scientific and launch gates remain unchanged.

## Observed evidence

Two approved SSH connections to hpc-login through <cluster-ssh-ip> succeeded, reporting `<cluster-login-node>`, kernel `4.18.0-553.126.1.el8_10.x86_64`. Each had a 45-second process timeout. An initial sandbox-only SSH system-configuration permissions failure was resolved by approved escalation, without configuration changes. Three attempts total; no additional probes.

| Read-only check | Observation | Limit of inference |
| --- | --- | --- |
| Executable hpc-login | `/usr/sbin/fuse2fs`, `/usr/bin/unshare`, `/usr/sbin/mke2fs` found | Availability does not establish mount permission or confinement |
| Device entries | `/dev/fuse` character device 10:229, mode 666; `/dev/loop-control` 10:237, mode 600 root:root; no `/dev/loop0` listing | FUSE entry is accessible by mode; loop control is not accessible by ordinary user mode |
| Kernel filesystem list | `fuseblk`, `fuse`, `fusectl` present | Kernel support alone does not establish a usable unprivileged mount path |
| Namespace configuration | `/proc/sys/user/max_user_namespaces` = 1546766 | Nonzero limit does not prove user/mount namespaces can be created or used in Slurm jobs |
| Process flags | `CapEff=0000000000000000`, `NoNewPrivs=0`, `Seccomp=0` | Observed SSH command context only; no elevated capability demonstrated |
| RPM inventory | fuse-libs 2.9.7-19.el8; e2fsprogs 1.45.6-7.el8_10; util-linux 2.32.1-48.el8_10 | Packages report installed components, not effective runtime enforcement |
| Missing RPMs / PATH commands | fuse, fuse3, fuse3-libs, bubblewrap, apptainer, singularity RPMs absent; fusermount, fusermount3, bwrap, bubblewrap, squashfuse, apptainer, singularity absent from checked PATH | Does not exclude software in unexamined site/module locations |
| Exact helper/config paths | No entries printed for `/usr/bin/fusermount`, `/bin/fusermount`, `/usr/bin/fusermount3`, `/usr/bin/bwrap`, `/etc/fuse.conf`, `/etc/apptainer/apptainer.conf`, `/etc/singularity/singularity.conf` | Those standard paths did not pass existence checks; not an exhaustive host search |
| Version/help commands | fuse2fs 1.45.6, FUSE library 2.9.7, kernel interface 7.19; unshare 2.32.1 | Help advertises image/device mounting, not verified bounded accounting or confinement |

Conditional `module -t avail apptainer singularity` produced no output; this does not distinguish an unavailable module function from no matching modules. Optional user-namespace sysctl paths printed no values; no restriction policy is inferred from their absence. No namespace creation, mount, file allocation, permission change, package install, scheduler query or compute-node access occurred. Queue/receipts were not refreshed because no submission was contemplated.

## Decision and next step

The candidate FUSE route has some prerequisites but no verified mount helper or confinement launcher. Neither a fixed-capacity backing store nor host metadata bounds, durable recovery, GPU access under confinement, descendant escape prevention, scheduler output routing or compute-node support has been validated. The in-memory ledger tests do not establish any of these properties. Do not integrate or launch on the strength of executable availability.

Request operational evidence for one of these routes before site integration:

- **A (recommended):** provide an isolated site-enforced storage root and quota identity with a hard limit and enforcement/overshoot semantics within 100 GiB, plus writer routing/confinement support. Use the amended requirements in [storage inspection](STORAGE_SITE_INSPECTION_V1.md#storage-budget-amendment--2026-10-26-utc); shared user/group/project-0 quota is insufficient.
- **B:** provide the site-supported unprivileged mount and confinement runtime paths/instructions available on the intended compute nodes. Then prepare a concrete CPU-only fixture plan with at most 64 MiB backing to validate the [bounded-writer design](BOUNDED_WRITER_DESIGN_V1.md), including failure and escape cases, before execution. Runtime availability alone will not close the enforcement gate.

Both routes retain the 100 GiB ceiling, frozen scientific sources and current scientific approval gates. This inspection spent no allocation/GPU budget and authorizes no administrator communication, quota change, package installation or evaluation job. No implementation changed; tests were not rerun. Prior 78-test result applies only to local ledger/storage/serial mechanics.
