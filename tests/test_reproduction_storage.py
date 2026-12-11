"""Aggregate accounting and real in-flight termination, without Slurm."""
import json
import os
from pathlib import Path
import signal
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/slurm'))
from reproduction_storage import StorageBudget, watchdog
from reproduction_pilot import run_child
import reproduction_runtime as runtime
from test_reproduction_runtime import allocation, plan


def test_aggregate_partial_logs_views_and_sparse(tmp_path):
    root = tmp_path/'root'; root.mkdir()
    for name in ('old', 'active', 'scoring'):
        (root/name).mkdir()
    (root/'old/a.npz').write_bytes(b'a'*100)
    (root/'active/partial.tmp').write_bytes(b'b'*100)
    (root/'active/stdout').write_bytes(b'log')
    (root/'scoring/view').symlink_to(root/'old/a.npz')
    with (root/'active/sparse').open('wb') as stream:
        stream.truncate(1024*1024)
    guard = StorageBudget(root)
    result = guard(time.monotonic()+5)
    assert result['bytes'] >= 1024*1024+203
    assert result['entries'] == 8
    guard.limit = result['bytes']
    with pytest.raises(ValueError, match='limit reached'):
        guard(time.monotonic()+5)


@pytest.mark.parametrize('kind', ['external', 'dangling', 'directory', 'fifo'])
def test_unsafe_entries(tmp_path, kind):
    root = tmp_path/'root'; root.mkdir()
    target = tmp_path/'target'; target.write_text('data')
    if kind == 'fifo': os.mkfifo(root/'bad')
    else:
        (root/'bad').symlink_to({'external': target, 'dangling': root/'absent',
                               'directory': root}[kind])
    with pytest.raises((ValueError, FileNotFoundError)):
        StorageBudget(root)(time.monotonic()+5)


def test_deadline_free_space_and_identity(tmp_path):
    root = tmp_path/'root'; root.mkdir()
    guard = StorageBudget(root, reserve=10**30)
    with pytest.raises(TimeoutError): guard(time.monotonic()-1)
    with pytest.raises(ValueError, match='free-space'): guard(time.monotonic()+5)
    root.rename(tmp_path/'old'); root.mkdir()
    with pytest.raises(ValueError, match='identity'): guard(time.monotonic()+5)


@pytest.mark.parametrize('runner', ['generation', 'scoring'])
def test_watchdog_kills_real_child_and_latches(tmp_path, monkeypatch, runner):
    records = tmp_path/'records'; records.mkdir()
    output = tmp_path/'outputs'; output.mkdir()
    guard = StorageBudget(output, limit=65536)
    old = signal.getsignal(signal.SIGALRM)
    start = time.monotonic()
    with pytest.raises(ValueError, match='storage limit'):
        with watchdog(guard, start+10, interval=.02):
            # Simulate a nested scoring wrapper catching the interruption.
            try:
                command = [sys.executable, '-c',
                    "import pathlib,time; pathlib.Path('blob').write_bytes(b'x'*131072); time.sleep(30)"]
                if runner == 'generation':
                    run_child(command, cwd=output, records=records, name='writer', deadline=start+10)
                else:
                    import reproduction_scoring as scoring
                    original = scoring.subprocess.Popen
                    def spawn(argv, **kwargs):
                        kwargs['cwd'] = output
                        return original(command, **kwargs)
                    monkeypatch.setattr(scoring.subprocess, 'Popen', spawn)
                    scoring.run_stage('writer', records, start+10, dict(os.environ))
            except ValueError:
                pass
    assert time.monotonic()-start < 5
    assert signal.getsignal(signal.SIGALRM) == old
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)
    assert json.loads((records/'writer.timing.json').read_text())['status'] == 'failed'


def test_existing_timer_preserved(tmp_path):
    signal.setitimer(signal.ITIMER_REAL, 30)
    try:
        with pytest.raises(ValueError, match='already in use'):
            with watchdog(lambda _: None, time.monotonic()+5): pass
        assert signal.getitimer(signal.ITIMER_REAL)[0] > 25
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


@pytest.mark.parametrize('stage', ['verify', 'generation', 'audit', 'scoring'])
def test_runtime_periodic_failure_all_stages(tmp_path, monkeypatch, stage):
    active = [False]
    checks = [0]
    def storage(deadline):
        checks[0] += 1
        if active[0]: raise ValueError('in-flight storage failure')
    def block(*a, **kw):
        active[0] = True
        time.sleep(2)
        pytest.fail('watchdog did not interrupt')
    def short_watchdog(check, deadline):
        return watchdog(check, deadline, interval=.02)
    monkeypatch.setattr(runtime, 'watchdog', short_watchdog)
    monkeypatch.setattr(runtime, 'run_child', block if stage == 'generation' else lambda *a, **k: None)
    monkeypatch.setattr(runtime.reproduction_scoring, 'execute', block)
    spec = runtime.allocations()[-1 if stage == 'scoring' else 0]
    result = runtime.execute(plan(tmp_path), spec['key'], tmp_path/'attempt', allocation(spec), '123',
        storage=storage, verify=block if stage == 'verify' else lambda *a: None, audit=block)
    assert result['status'] == 'failed' and 'in-flight storage failure' in result['error']
    assert checks[0] >= 2
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)
