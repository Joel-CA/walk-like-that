"""Submit sampling ablation v1 runs to cluster with configurable concurrency (default 2 parallel chains).

Splits arms across independent seed chains:
- Chain 1 (Seed 5021): Arms 0, 1, 2, 3 (Control A, Stride B, Weight C, Joint D)
- Chain 2 (Seed 5022): Arms 4, 5, 6, 7 (Control A, Stride B, Weight C, Joint D)

Within each chain, arms run sequentially with afterany dependencies. Both chains
start immediately, guaranteeing exactly 2 active GPU runs concurrently without
blocking across seeds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional


DEFAULT_REMOTE_REPO = os.environ.get("WLT_REMOTE_REPO", "$REMOTE_REPO")
DEFAULT_REMOTE_ROOT = os.environ.get(
    "WLT_REMOTE_ROOT", f"{DEFAULT_REMOTE_REPO}/runs/sampling_ablation_v1_20261110"
)
DEFAULT_REMOTE_SOURCE = f"{DEFAULT_REMOTE_ROOT}/source"
DEFAULT_PLAN_HASH = "cc97abf6fa2ed61c5a565c95b13d60ff034928c420cd44618f692752cde126dc"
DEFAULT_RECEIPT = "experiments/reproduction/sampling_ablation_v1_launch.json"

CLUSTER_SSH_OPTIONS = [
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=15",
    "-o", "ServerAliveInterval=10",
    "-o", "ServerAliveCountMax=2",
    "-o", "ControlMaster=no",
    "-o", "ControlPath=none",
]


def compute_file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def partition_chains(arms: List[Dict[str, Any]], concurrency: int = 2) -> List[List[tuple[int, Dict[str, Any]]]]:
    """Partition arms into concurrent serial chains.
    For concurrency=2 with seeds 5021 and 5022, returns two lists:
    Chain 0: seed 5021 arms (0, 1, 2, 3)
    Chain 1: seed 5022 arms (4, 5, 6, 7)
    """
    indexed = list(enumerate(arms))
    if concurrency == 2:
        # Group by seed: 5021 in chain 0, 5022 in chain 1
        chain_5021 = [(i, arm) for i, arm in indexed if arm.get("seed") == 5021]
        chain_5022 = [(i, arm) for i, arm in indexed if arm.get("seed") == 5022]
        if chain_5021 and chain_5022 and len(chain_5021) + len(chain_5022) == len(arms):
            return [chain_5021, chain_5022]

    # General round-robin fallback for other concurrency values
    chains: List[List[tuple[int, Dict[str, Any]]]] = [[] for _ in range(concurrency)]
    for i, item in enumerate(indexed):
        chains[i % concurrency].append(item)
    return chains


def build_sbatch_command(
    arm_index: int,
    arm: Dict[str, Any],
    plan_sha256: str,
    remote_root: str,
    dependency: Optional[str] = None,
    time_limit: str = "06:00:00",
) -> List[str]:
    name = arm["name"]  # e.g. seed5021_A
    seed = arm.get("seed", 0)
    cond = name.split("_")[-1] if "_" in name else str(arm_index)
    job_name = f"wlt-s{seed}-{cond}"
    comment = f"wlt-sampling-v1-{plan_sha256[:12]}"
    log_path = f"{remote_root}/logs/{name}_%j.out"

    cmd = [
        "sbatch",
        "--parsable",
        f"--job-name={job_name}",
        f"--comment={comment}",
        f"--time={time_limit}",
        f"--output={log_path}",
    ]
    if dependency:
        cmd.append(f"--dependency=afterany:{dependency}")

    cmd.extend([
        "scripts/slurm/sampling_pilot.slurm",
        str(arm_index),
        plan_sha256,
    ])
    return cmd


def execute_command(
    cmd: List[str],
    ssh_host: Optional[str] = None,
    cwd: Optional[str] = None,
    remote_source: str = DEFAULT_REMOTE_SOURCE,
) -> str:
    """Execute command either directly or over ssh."""
    if ssh_host:
        import shlex
        remote_cwd = cwd or remote_source
        quoted = " ".join(shlex.quote(c) for c in cmd)
        full_ssh = [
            "ssh",
            *CLUSTER_SSH_OPTIONS,
            ssh_host,
            f"cd {remote_cwd} && {quoted}",
        ]
        proc = subprocess.run(full_ssh, capture_output=True, text=True, check=True)
        return proc.stdout.strip()
    else:
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True)
        return proc.stdout.strip()


def submit_sampling_grid(
    plan_path: Path,
    expected_hash: str = DEFAULT_PLAN_HASH,
    remote_root: str = DEFAULT_REMOTE_ROOT,
    remote_repo: str = DEFAULT_REMOTE_REPO,
    remote_source: Optional[str] = None,
    concurrency: int = 2,
    time_limit: str = "06:00:00",
    ssh_host: Optional[str] = None,
    dry_run: bool = False,
    receipt_path: Optional[Path] = None,
) -> Dict[str, Any]:
    plan_data = json.loads(plan_path.read_text())
    plan_hash = compute_file_sha256(plan_path)
    if plan_hash != expected_hash:
        raise ValueError(f"Plan digest mismatch: expected {expected_hash}, got {plan_hash}")

    arms = plan_data.get("arms", [])
    if not arms:
        raise ValueError("Plan contains no arms")

    chains = partition_chains(arms, concurrency=concurrency)
    submissions: List[Dict[str, Any]] = []
    effective_remote_source = remote_source or f"{remote_root}/source"

    # Submit each chain sequentially so dependencies can be chained
    simulated_id = 14002500
    for chain_idx, chain in enumerate(chains):
        prior_job_id: Optional[str] = None
        for arm_index, arm in chain:
            dep = prior_job_id
            cmd = build_sbatch_command(
                arm_index=arm_index,
                arm=arm,
                plan_sha256=plan_hash,
                remote_root=remote_root,
                dependency=dep,
                time_limit=time_limit,
            )

            if dry_run:
                job_id = str(simulated_id)
                simulated_id += 1
            else:
                out = execute_command(
                    cmd,
                    ssh_host=ssh_host,
                    cwd=effective_remote_source if ssh_host else str(plan_path.parent),
                )
                # sbatch --parsable outputs <jobid>;<cluster> or just <jobid>
                job_id = out.split(";")[0].strip()

            entry = {
                "arm_index": arm_index,
                "arm_name": arm["name"],
                "seed": arm.get("seed"),
                "chain_index": chain_idx,
                "slurm_job_id": job_id,
                "dependency": dep,
                "command": cmd,
                "submitted_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            submissions.append(entry)
            prior_job_id = job_id

    receipt = {
        "status": "dry_run" if dry_run else "submitted",
        "concurrency": concurrency,
        "chains_count": len(chains),
        "plan_sha256": plan_hash,
        "remote_root": remote_root,
        "jobs": submissions,
        "submission_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if receipt_path:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")

    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("runs/sampling_ablation_v1_20261110/staging/plan.json"))
    parser.add_argument("--plan-sha256", default=DEFAULT_PLAN_HASH)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--time-limit", default="06:00:00")
    parser.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT)
    parser.add_argument("--remote-repo", default=DEFAULT_REMOTE_REPO, help="Remote repository root directory")
    parser.add_argument("--remote-source", default=None, help="Remote immutable source directory (default: <remote-root>/source)")
    parser.add_argument("--ssh", default=os.environ.get("WLT_CLUSTER_SSH_HOST"), help="SSH host alias (or set WLT_CLUSTER_SSH_HOST)")
    parser.add_argument("--dry-run", action="store_true", help="Simulate submission without running sbatch")
    parser.add_argument("--receipt", type=Path, default=Path(DEFAULT_RECEIPT))
    args = parser.parse_args()

    receipt = submit_sampling_grid(
        plan_path=args.plan,
        expected_hash=args.plan_sha256,
        remote_root=args.remote_root,
        remote_repo=args.remote_repo,
        remote_source=args.remote_source,
        concurrency=args.concurrency,
        time_limit=args.time_limit,
        ssh_host=args.ssh,
        dry_run=args.dry_run,
        receipt_path=args.receipt,
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
