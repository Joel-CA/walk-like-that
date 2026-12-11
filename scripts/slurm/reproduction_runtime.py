"""Allocation runtime core; not a live launcher.

Trusted site hooks verify the pinned bundle/inputs, CUDA, output ownership and
storage, and audit exact shard payloads. Hooks receive the shared deadline and
must use bounded child processes. No hook may submit jobs or retry generation.
"""
from contextlib import ExitStack
import datetime as dt
import os
from pathlib import Path
import signal
import time

from reproduction_pilot import digest, generation_command, run_child, write_json
from reproduction_serial import allocations, require
import reproduction_scoring
from reproduction_storage import watchdog


def allocation_deadline(raw, job_id, spec, *, now=None, monotonic=None):
    require(spec in allocations(), 'Unknown allocation')
    fields = dict(item.split('=', 1) for item in raw.split() if '=' in item)
    require(fields.get('JobId') == job_id and fields.get('JobState') == 'RUNNING',
            'Expected current running allocation')
    require(fields.get('NumNodes') == '1' and fields.get('NumCPUs') == '4'
            and fields.get('NumTasks') == '1', 'Expected one node/task and four CPUs')
    require(fields.get('TimeLimit') == ('12:00:00' if spec['gpus'] else '08:00:00'),
            'Allocation time differs from approval')
    tres = dict(item.split('=', 1) for item in fields.get('AllocTRES', '').split(',') if '=' in item)
    require(tres.get('mem') in ('32G', '32768M'), 'Expected 32 GiB')
    gpu = {k: v for k, v in tres.items() if k.startswith('gres/gpu')}
    require(gpu == {'gres/gpu': '1', 'gres/gpu:v100': '1'} if spec['gpus']
            else all(v == '0' for v in gpu.values()), 'Unexpected allocated GPU resources')
    end = dt.datetime.fromisoformat(fields['EndTime']).timestamp()
    remaining = min(spec['seconds'], end-(time.time() if now is None else now))-60
    require(remaining > 0, 'No usable allocation time remains')
    return (time.monotonic() if monotonic is None else monotonic)+remaining


def remaining(deadline):
    seconds = deadline-time.monotonic()
    if seconds <= 0:
        raise TimeoutError('Allocation deadline reached')
    return seconds


def execute(plan, key, attempt, raw_allocation, job_id, *, verify, audit, storage):
    """Run once, retaining an exclusive attempt even on preflight failure.

    plan: snapshot, generation (CLI input paths), scoring (wrapper plan).
    verify(plan, spec, deadline): verifies pinned plan/runtime/scientific inputs,
      semantic checkpoint/schedule acceptance, CUDA (generation only), stopped
      predecessor writers and exclusive output roots; returns normally on success.
    audit(plan, spec, output, deadline): writes/verifies durable shard inventory and
      all exact scheduled payloads; returns {complete: True, counts, inventory,
      inventory_sha256}. CPU scoring uses the scoring wrapper's own post-audit.
    storage(deadline): enforces aggregate 50 GiB allowance and free-space gates.

    Storage is checked periodically across all stages and at boundaries. The
    site must supply aggregate accounting and a hard quota/write-growth bound;
    periodic detection alone cannot guarantee zero overshoot. No CLI is exposed.
    """
    spec = next((s for s in allocations() if s['key'] == key), None)
    require(spec is not None, 'Unknown allocation key')
    attempt = Path(attempt).resolve()
    attempt.mkdir(exist_ok=False)
    result = dict(status='running', complete=False, allocation=spec, job_id=job_id)
    write_json(attempt/'result.json', result)
    previous = {}
    guards = ExitStack()
    environment = {k: os.environ.get(k) for k in
                   ('PYTHONPATH', 'PYTHONDONTWRITEBYTECODE', 'OPENBLAS_NUM_THREADS',
                    'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}
    try:
        def interrupted(signum, _frame):
            raise InterruptedError(f'Received signal {signum}')
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            previous[sig] = signal.signal(sig, interrupted)
        deadline = allocation_deadline(raw_allocation, job_id, spec)
        remaining(deadline)
        checked_storage = guards.enter_context(watchdog(storage, deadline))
        write_json(attempt/'plan.json', plan)
        (attempt/'allocation.txt').write_text(raw_allocation)
        verify(plan, spec, deadline)
        remaining(deadline)
        checked_storage()
        if spec['kind'] == 'generation':
            snapshot = Path(plan['snapshot']).resolve()
            generation = dict(plan['generation'])
            # Runtime owns this new output root, never shared with another shard.
            output = attempt/'outputs'
            output.mkdir(exist_ok=False)
            generation['output'] = str(output)
            os.environ.update(PYTHONPATH=str(snapshot), PYTHONDONTWRITEBYTECODE='1',
                              OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
            for shard in spec['specs']:
                remaining(deadline)
                run_child(generation_command(generation, shard), cwd=snapshot,
                          records=attempt, name=shard['kind'], deadline=deadline)
                checked_storage()
            evidence = audit(plan, spec, output, deadline)
            require(evidence['complete'] is True and evidence['counts'] ==
                    {s['kind']: s['count'] for s in spec['specs']}, 'Incomplete shard audit')
            require(digest(evidence['inventory']) == evidence['inventory_sha256'],
                    'Inventory identity mismatch')
            write_json(attempt/'verified.json', evidence)
        else:
            shards = plan['scoring']['shards']
            require(len(shards) == 10 and len({str(Path(s['root']).resolve()) for s in shards}) == 10
                    and len({str(Path(s['inventory']).resolve()) for s in shards}) == 10,
                    'Scoring requires ten distinct pinned generation inventories')
            scored = reproduction_scoring.execute(plan['scoring'], attempt/'scoring',
                                                 min(remaining(deadline), 28800-60))
            require(scored['complete'] is True and scored['status'] == 'completed',
                    'Scoring failed; retain evidence and do not retry')
            write_json(attempt/'verified.json', scored)
        checked_storage()
        remaining(deadline)
        guards.close()
        result.update(status='completed', complete=True,
                      verification_sha256=digest(attempt/'verified.json'))
    except BaseException as exc:
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    finally:
        guards.__exit__(Exception, Exception(), None)
        if hasattr(storage, 'last'):
            result['storage'] = storage.last
        write_json(attempt/'result.json', result)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        for key, value in environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return result
