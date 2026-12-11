"""Tests for submit_sampling_ablation.py."""

from pathlib import Path
import tempfile
import json
import pytest

from scripts.slurm.submit_sampling_ablation import (
    DEFAULT_REMOTE_REPO,
    DEFAULT_REMOTE_ROOT,
    DEFAULT_REMOTE_SOURCE,
    CLUSTER_SSH_OPTIONS,
    compute_file_sha256,
    partition_chains,
    build_sbatch_command,
    execute_command,
    submit_sampling_grid,
)


def test_partition_chains_concurrency_2():
    arms = [
        {"name": "seed5021_A", "seed": 5021},
        {"name": "seed5021_B", "seed": 5021},
        {"name": "seed5021_C", "seed": 5021},
        {"name": "seed5021_D", "seed": 5021},
        {"name": "seed5022_A", "seed": 5022},
        {"name": "seed5022_B", "seed": 5022},
        {"name": "seed5022_C", "seed": 5022},
        {"name": "seed5022_D", "seed": 5022},
    ]
    chains = partition_chains(arms, concurrency=2)
    assert len(chains) == 2
    # Chain 0 should have seed 5021 (indices 0, 1, 2, 3)
    assert [idx for idx, _ in chains[0]] == [0, 1, 2, 3]
    # Chain 1 should have seed 5022 (indices 4, 5, 6, 7)
    assert [idx for idx, _ in chains[1]] == [4, 5, 6, 7]


def test_build_sbatch_command():
    arm = {"name": "seed5021_A", "seed": 5021}
    cmd = build_sbatch_command(
        arm_index=0,
        arm=arm,
        plan_sha256="cc97abf6fa2ed61c5a565c95b13d60ff034928c420cd44618f692752cde126dc",
        remote_root="/root/dir",
        dependency=None,
    )
    assert cmd[0] == "sbatch"
    assert "--job-name=wlt-s5021-A" in cmd
    assert "--comment=wlt-sampling-v1-cc97abf6fa2e" in cmd
    assert "--output=/root/dir/logs/seed5021_A_%j.out" in cmd
    assert not any(arg.startswith("--dependency=") for arg in cmd)

    cmd_dep = build_sbatch_command(
        arm_index=1,
        arm={"name": "seed5021_B", "seed": 5021},
        plan_sha256="cc97abf6fa2ed61c5a565c95b13d60ff034928c420cd44618f692752cde126dc",
        remote_root="/root/dir",
        dependency="123456",
    )
    assert "--dependency=afterany:123456" in cmd_dep
    assert "--job-name=wlt-s5021-B" in cmd_dep


def test_submit_sampling_grid_dry_run():
    plan_file = Path("runs/sampling_ablation_v1_20261110/staging/plan.json")
    if not plan_file.exists():
        pytest.skip("Staged plan file not found locally")

    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        receipt_path = Path(f.name)
        receipt = submit_sampling_grid(
            plan_path=plan_file,
            concurrency=2,
            dry_run=True,
            receipt_path=receipt_path,
        )
        assert receipt["status"] == "dry_run"
        assert receipt["concurrency"] == 2
        assert len(receipt["jobs"]) == 8

        # Check dependencies: job 0 and job 4 should have None
        jobs = receipt["jobs"]
        assert jobs[0]["dependency"] is None
        assert jobs[0]["arm_name"] == "seed5021_A"

        assert jobs[1]["dependency"] == jobs[0]["slurm_job_id"]
        assert jobs[1]["arm_name"] == "seed5021_B"

        assert jobs[2]["dependency"] == jobs[1]["slurm_job_id"]
        assert jobs[3]["dependency"] == jobs[2]["slurm_job_id"]

        assert jobs[4]["dependency"] is None
        assert jobs[4]["arm_name"] == "seed5022_A"

        assert jobs[5]["dependency"] == jobs[4]["slurm_job_id"]
        assert jobs[6]["dependency"] == jobs[5]["slurm_job_id"]
        assert jobs[7]["dependency"] == jobs[6]["slurm_job_id"]

        # Check receipt file written
        saved_receipt = json.loads(receipt_path.read_text())
        assert saved_receipt["concurrency"] == 2
        assert len(saved_receipt["jobs"]) == 8


def test_execute_command_local(monkeypatch):
    calls = []

    class DummyProc:
        stdout = "output_test\n"

    def mock_run(cmd, cwd=None, capture_output=True, text=True, check=True):
        calls.append({"cmd": cmd, "cwd": cwd})
        return DummyProc()

    monkeypatch.setattr("subprocess.run", mock_run)
    res = execute_command(["echo", "hello"], cwd="/some/dir")
    assert res == "output_test"
    assert len(calls) == 1
    assert calls[0]["cmd"] == ["echo", "hello"]
    assert calls[0]["cwd"] == "/some/dir"


def test_execute_command_ssh(monkeypatch):
    calls = []

    class DummyProc:
        stdout = "14002501;hpc-login\n"

    def mock_run(cmd, capture_output=True, text=True, check=True):
        calls.append({"cmd": cmd})
        return DummyProc()

    monkeypatch.setattr("subprocess.run", mock_run)

    # Default remote source resolution
    res = execute_command(["sbatch", "job.slurm"], ssh_host="hpc-login")
    assert res == "14002501;hpc-login"
    assert len(calls) == 1
    full_cmd = calls[0]["cmd"]
    assert full_cmd[0] == "ssh"
    # Ensure policy flags are present
    assert "-o" in full_cmd
    assert "BatchMode=yes" in full_cmd
    assert "hpc-login" in full_cmd
    # Ensure remote cwd is DEFAULT_REMOTE_SOURCE
    remote_script = full_cmd[-1]
    assert f"cd {DEFAULT_REMOTE_SOURCE} &&" in remote_script
    assert "sbatch job.slurm" in remote_script

    # Explicit remote cwd
    res2 = execute_command(["sbatch", "job.slurm"], ssh_host="hpc-login", cwd="/custom/path")
    assert res2 == "14002501;hpc-login"
    assert len(calls) == 2
    assert "cd /custom/path &&" in calls[1]["cmd"][-1]

