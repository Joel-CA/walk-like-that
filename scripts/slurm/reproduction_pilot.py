"""One approved pilot attempt; orchestration only, no submission or retry."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


SPECS = [dict(kind='transition', start=0, count=5), dict(kind='single', start=0, count=1)]


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def event(directory, **record):
    record['utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
    with (directory / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(record, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def allocation_deadline(raw, job_id, now=None):
    """Validate scheduler allocation, then leave 60s for durable shutdown."""
    fields = dict(item.split('=', 1) for item in raw.split() if '=' in item)
    if fields.get('JobId') != job_id or fields.get('JobState') != 'RUNNING':
        raise ValueError('Expected the current running Slurm allocation')
    if fields.get('NumNodes') != '1' or fields.get('NumCPUs') != '4':
        raise ValueError('Expected one node and four CPUs')
    if fields.get('TimeLimit') != '01:00:00':
        raise ValueError('Expected exactly the approved one-hour allocation')
    tres = dict(item.split('=', 1) for item in fields.get('AllocTRES', '').split(',') if '=' in item)
    if tres.get('gres/gpu') != '1' or tres.get('gres/gpu:v100') != '1':
        raise ValueError('Expected exactly one allocated V100')
    if tres.get('mem') not in ('32G', '32768M'):
        raise ValueError('Expected the approved 32 GiB allocation')
    # Slurm emits local timestamps without a timezone; timestamp() uses node TZ.
    end = dt.datetime.fromisoformat(fields['EndTime']).timestamp()
    remaining = min(3600, end - (time.time() if now is None else now)) - 60
    if remaining <= 0:
        raise TimeoutError('Insufficient allocation time remains')
    return time.monotonic() + remaining


def run_child(argv, *, cwd, records, name, deadline, stdin=None):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('Pilot allocation deadline reached')
    record = dict(name=name, argv=argv, status='running')
    event(records, **record)
    started = time.monotonic()
    process = None
    try:
        with (records / (name + '.stdout')).open('wb') as out, (records / (name + '.stderr')).open('wb') as err:
            process = subprocess.Popen(argv, cwd=cwd, stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                                       stdout=out, stderr=err, start_new_session=True)
            process.communicate(input=stdin, timeout=remaining)
        record['returncode'] = process.returncode
        if process.returncode:
            raise RuntimeError(f'{name} exited {process.returncode}')
        record['status'] = 'completed'
    except BaseException as exc:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        record['elapsed_seconds'] = time.monotonic() - started
        write_json(records / (name + '.timing.json'), record)
        event(records, **record)


def generation_command(plan, spec):
    argv = [sys.executable, '-m', 'walk_like_that.evaluation.reproduction_generate']
    for key in ('checkpoint', 'data', 'data_manifest', 'schedule', 'classifier', 'classifier_acceptance', 'output'):
        argv += ['--' + key.replace('_', '-'), plan[key]]
    for key in ('kind', 'start', 'count'):
        argv += ['--' + key, str(spec[key])]
    return argv + ['--device', 'cuda']


def inventory(output, preflight, plan):
    files = {str(p.relative_to(output)): dict(bytes=p.stat().st_size, sha256=digest(p))
             for p in sorted(output.rglob('*')) if p.is_file()}
    completed = []
    for kind, cases in preflight.get('selected_cases', {}).items():
        for case in cases:
            stem = kind + '/' + case['id']
            if stem + '.npz' not in files or stem + '.json' not in files:
                continue
            report = json.loads((output / (stem + '.json')).read_text())
            if (report['case'] != case or report['rollout_sha256'] != files[stem + '.npz']['sha256'] or
                    report['checkpoint_sha256'] != plan['checkpoint_sha256'] or
                    report['classifier_sha256'] != plan['classifier_sha256'] or
                    report['schedule_sha256'] != preflight['schedule_sha256'] or
                    report['data_protocol_sha256'] != preflight['data_protocol_sha256']):
                raise ValueError('Pilot artifact provenance mismatch: ' + stem)
            completed.append(stem)
    return dict(files=files, completed_cases=completed, completed_count=len(completed), required_count=6)


def execute(bundle):
    bundle = bundle.resolve()
    # Exclusive attempt directory is deliberately retained on all failures.
    records = bundle / 'attempt'
    records.mkdir(exist_ok=False)
    result = dict(status='running', job_id=os.environ.get('SLURM_JOB_ID'), required_cases=6,
                  peak_gpu_memory_bytes=None, peak_gpu_memory_note='Not instrumented; no peak estimate claimed')
    write_json(records / 'result.json', result)
    event(records, name='pilot', status='started', job_id=result['job_id'])
    started = time.monotonic()
    preflight = {}
    plan = None
    output = None
    try:
        manifest = json.loads((bundle / 'wrapper_manifest.json').read_text())
        for name in ('pilot_plan.json', 'verify_inputs.py', 'reproduction_pilot.py', 'reproduction_pilot.slurm'):
            if digest(bundle / name) != manifest[name]:
                raise ValueError('Wrapper bundle checksum mismatch: ' + name)
        if Path(__file__).resolve() != bundle / 'reproduction_pilot.py':
            raise ValueError('Execute the verified staged wrapper')
        plan = json.loads((bundle / 'pilot_plan.json').read_text())
        if plan['invocations'] != SPECS or plan['allocation'] != dict(
                gpus=1, gpu_type='v100', cpus=4, memory='32G', walltime='01:00:00', max_gpu_hours=1):
            raise ValueError('Pilot scope differs from approval')
        if bundle != Path(plan['proposed_remote_root']):
            raise ValueError('Expected the approved isolated remote root')
        snapshot = bundle / 'snapshot'
        output = snapshot / plan['output']
        if output.exists():
            # Never inventory or attribute outputs from a previous attempt.
            output = None
            raise FileExistsError('Pilot outputs already exist; reconcile before any further action')
        if not result['job_id']:
            raise ValueError('Pilot requires a Slurm allocation')
        run_child(['scontrol', 'show', 'job', '-o', result['job_id']], cwd=bundle, records=records,
                  name='allocation', deadline=time.monotonic() + 15)
        raw = (records / 'allocation.stdout').read_text()
        deadline = allocation_deadline(raw, result['job_id'])
        run_child(['nvidia-smi', '--query-gpu=name,uuid,memory.total', '--format=csv,noheader'],
                  cwd=bundle, records=records, name='gpu', deadline=min(deadline, time.monotonic() + 15))
        # Import resolution is pinned to the immutable isolated scientific source.
        os.environ['PYTHONPATH'] = str(snapshot)
        os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
        cuda_probe = (
            'import json,sys,torch; '
            'assert torch.cuda.is_available() and torch.cuda.device_count()==1, "One visible CUDA device required"; '
            'name=torch.cuda.get_device_name(0); assert "V100" in name, name; '
            'print(json.dumps(dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,'
            'gpu=name,total_memory_bytes=torch.cuda.get_device_properties(0).total_memory)))'
        )
        run_child([sys.executable, '-c', cuda_probe], cwd=snapshot, records=records,
                  name='cuda', deadline=deadline)
        runtime_plan = dict(plan, source_root=str(snapshot))
        write_json(records / 'runtime_plan.json', runtime_plan)
        run_child([sys.executable, str(bundle / 'verify_inputs.py')], cwd=snapshot, records=records,
                  name='preflight', deadline=deadline, stdin=json.dumps(runtime_plan).encode())
        preflight = json.loads((records / 'preflight.stdout').read_text())
        if preflight['status'] != 'verified' or not preflight['model_and_classifier_state_loaded']:
            raise ValueError('Semantic preflight did not verify inputs')
        for spec in SPECS:
            run_child(generation_command(plan, spec), cwd=snapshot, records=records,
                      name=spec['kind'], deadline=deadline)
        result['status'] = 'completed'
    except BaseException as exc:
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    finally:
        try:
            if output is not None and plan is not None:
                artifacts = inventory(output, preflight, plan)
                write_json(records / 'artifacts.json', artifacts)
                result['completed_cases'] = artifacts['completed_count']
                if result['status'] == 'completed' and artifacts['completed_count'] != 6:
                    raise ValueError('Successful commands did not produce all six verified cases')
        except BaseException as exc:
            result.update(status='failed', inventory_error=f'{type(exc).__name__}: {exc}')
        result['elapsed_seconds'] = time.monotonic() - started
        write_json(records / 'result.json', result)
        event(records, name='pilot', **result)
    return 0 if result['status'] == 'completed' else 1


def interrupted(signum, _frame):
    raise InterruptedError(f'Received signal {signum}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    args = parser.parse_args()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, interrupted)
    sys.exit(execute(args.bundle))
