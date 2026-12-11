#!/usr/bin/env python3
"""Trusted cluster observation and exactly-once submission for the frozen joint run.

Agents do not call sbatch. The local controller submits only after a Codex review;
this helper independently rechecks the reviewed checkpoint and durable receipts.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import uuid

TERMINAL = {'COMPLETED', 'TIMEOUT', 'FAILED', 'CANCELLED', 'OUT_OF_MEMORY',
            'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL', 'DEADLINE', 'REVOKED'}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def read(path):
    if str(path) == '-':
        return json.load(sys.stdin)
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    temp.replace(path)
    fd = os.open(str(path.parent), os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def run(command):
    return subprocess.run(command, check=True, capture_output=True, text=True,
                          timeout=60).stdout


def job_status(job, runner=run):
    if not re.fullmatch(r'[0-9]+', str(job)):
        raise ValueError('Invalid Slurm job ID')
    queued = runner(['squeue', '--me', '--noheader', '--format=%i|%T'])
    for line in queued.splitlines():
        fields = line.strip().split('|')
        if fields[0] == str(job):
            return dict(job_id=str(job), job_state=fields[1], exit_code=None, active=True)
    accounting = runner(['sacct', '-X', '--noheader', '--parsable2', '--jobs', str(job),
                         '--format=JobIDRaw,State%40,ExitCode,ElapsedRaw'])
    for line in accounting.splitlines():
        fields = line.strip().split('|')
        if fields[0] == str(job):
            state = fields[1].split()[0].rstrip('+')
            return dict(job_id=str(job), job_state=state, exit_code=fields[2],
                        elapsed_seconds=int(fields[3]), active=state not in TERMINAL)
    # Accounting lag never counts as successful completion.
    return dict(job_id=str(job), job_state='UNKNOWN', exit_code=None, active=True)


def assert_close(a, b):
    if not (math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)):
        raise ValueError('Nonfinite or inconsistent metric aggregation')


def probe_membership(partition, style_protocol):
    """Check clip identities, not counts, against disjoint frozen partitions."""
    def split_sets(splits, key=None):
        result = {}
        used = set()
        for split, rows in splits.items():
            names = [r[key] for r in rows] if key else rows
            values = set(names)
            if len(values) != len(names) or used & values:
                raise ValueError('Duplicate or overlapping development/training/test partition identities')
            used.update(values)
            result[split] = values
        if not result['train'] or not result['development']:
            raise ValueError('Empty training/development partition')
        return result

    amass = split_sets(partition['splits'])
    style = split_sets(style_protocol['splits'], 'filename')
    names = [p for paths in partition['development_probes'].values() for p in paths]
    if len(set(names)) != len(names) or not names or not set(names) <= amass['development']:
        raise ValueError('AMASS development probe leakage or duplicate identity')
    return dict(
        amass=dict(probe_count=len(names), training_clips=len(amass['train']),
                   development_clips=len(amass['development']),
                   expected_ids_sha256=identity(sorted(names))),
        style=dict(probe_count=len(style['development']), training_clips=len(style['train']),
                   development_clips=len(style['development']),
                   expected_ids_sha256=identity(sorted(style['development']))),
        partition_splits_disjoint=True, probes_in_development=True,
        probes_excluded_from_training=True)


def epoch_report(output, epoch, partition, style_protocol):
    output = Path(output)
    membership = probe_membership(partition, style_protocol)
    amass = read(output/f'amass_development/epoch_{epoch:04d}.json')
    style = read(output/f'development/epoch_{epoch:04d}.json')
    source = read(output/f'source_metrics_epoch_{epoch:04d}.json')
    config = style_protocol['config']
    expected_pairs = {(seed, t) for seed in (101, 202) for t in (0, config['diffusion_steps']-1)}
    def validate_probes(row):
        probes = row['probes']
        if len(probes) != 4 or {(p['seed'], p['timestep']) for p in probes} != expected_pairs:
            raise ValueError('Incomplete or duplicate seed/timestep probes')
        if (not config['style_min'] <= row['reference_length'] <= config['style_max']
                or row['content_start'] != row['reference_length']
                or row.get('reference_start', 0) != 0):
            raise ValueError('Development reference/content windows overlap or changed')
        assert_close(row['mse'], sum(p['mse'] for p in probes)/len(probes))
    if amass['protocol_sha256'] != identity(partition):
        raise ValueError('AMASS report protocol mismatch')
    expected_probes = {n for names in partition['development_probes'].values() for n in names}
    rows = amass['clips']
    if len(rows) != len(expected_probes) or {r['path'] for r in rows} != expected_probes:
        raise ValueError('AMASS report probe membership mismatch')
    for row in rows:
        if row['path'] not in partition['development_probes'].get(row['subset'], []):
            raise ValueError('AMASS probe collection mismatch')
        validate_probes(row)
    if set(amass['per_subset_mse']) != set(partition['development_probes']):
        raise ValueError('AMASS collection coverage mismatch')
    for subset, value in amass['per_subset_mse'].items():
        values = [r['mse'] for r in rows if r['subset'] == subset]
        assert_close(value, sum(values)/len(values))
    assert_close(amass['macro_mse'], sum(amass['per_subset_mse'].values())/len(amass['per_subset_mse']))
    if style['data_protocol_sha256'] != identity(style_protocol):
        raise ValueError('100STYLE report protocol mismatch')
    expected_style = {r['filename'] for r in style_protocol['splits']['development']}
    style_rows = style['per_style']
    if len(style_rows) != len(expected_style) or {r['filename'] for r in style_rows} != expected_style:
        raise ValueError('100STYLE development membership mismatch')
    for row in style_rows:
        validate_probes(row)
    assert_close(style['macro_mse'], sum(r['mse'] for r in style_rows)/len(style_rows))
    count = style_protocol['sampling']['training_windows']
    if set(source) != {'100style', 'amass'}:
        raise ValueError('Training source coverage mismatch')
    for name in ('100style', 'amass'):
        if source[name]['samples'] != count or not math.isfinite(source[name]['mse']):
            raise ValueError('Training source count or finite-metric check failed')
    membership['amass']['observed_ids_sha256'] = identity(sorted(r['path'] for r in rows))
    membership['style']['observed_ids_sha256'] = identity(sorted(r['filename'] for r in style_rows))
    membership.update(exact_report_membership=True, seed_timestep_coverage=True,
                      reference_content_disjoint=True)
    return dict(epoch=epoch, amass_mse=amass['macro_mse'], style_mse=style['macro_mse'],
                per_subset=amass['per_subset_mse'], source=source, amass_probes=len(rows),
                style_probes=len(style_rows), probe_integrity=membership,
                preview=str(output/f'previews/epoch_{epoch:04d}.gif'))


def source_check(plan):
    source = Path(plan['source']).resolve()
    manifest = source/'source_hashes.json'
    if digest(manifest) != plan['source_hashes_sha256']:
        raise ValueError('Source hash manifest changed')
    for name, expected in read(manifest).items():
        path = (source/name).resolve()
        if not path.is_relative_to(source) or digest(path) != expected:
            raise ValueError('Frozen source file changed: '+name)


def observe(plan, job, after_epoch, runner=run):
    result = job_status(job, runner)
    result.update(checks={}, errors=[], epochs=[], candidate=None)
    output = Path(plan['output'])
    # Tqdm output can be enormous: only a bounded tail is ever read.
    log = Path(plan['log_root'])/f'training_{job}.log'
    if not log.exists():
        matches = list((Path(plan['log_root'])/'campaign_requests').glob(f'*/training_{job}.log'))
        log = matches[0] if matches else log
    if log.exists():
        with log.open('rb') as f:
            f.seek(max(0, log.stat().st_size-3500)); result['log_tail'] = f.read(3500).decode(errors='replace')
    if result['active']:
        result['next_review_epoch'] = after_epoch
        return result
    try:
        source_check(plan); result['checks']['source_hashes'] = True
        sys.path.insert(0, plan['source'])
        import torch
        from walk_like_that.data.amass_protocol import validate_protocol
        partition = read(plan['amass_protocol']); style = read(plan['data_manifest'])
        cache = Path(plan['amass_data']).resolve(); cache_manifest = read(cache/'manifest.json')
        validate_protocol(partition, cache_manifest, digest(cache/'manifest.json'))
        if identity(partition) != plan['partition_sha256']:
            raise ValueError('Campaign partition differs')
        result['checks']['partition'] = True
        result['partition_sha256'] = identity(partition)
        result['data_protocol_sha256'] = identity(style)
        baseline = output/f"epoch_{plan['original_start_epoch']:04d}.pt"
        if digest(baseline) != plan['initial_checkpoint_sha256']:
            raise ValueError('Baseline checkpoint changed')
        base = torch.load(baseline, map_location='cpu', weights_only=False)
        if digest(plan['style_data']) != base['dataset_sha256']:
            raise ValueError('100STYLE dataset changed')
        if digest(cache/'manifest.json') != base['joint_protocol']['amass_manifest_sha256']:
            raise ValueError('AMASS cache manifest changed')
        for entry in cache_manifest['entries']:
            path = (cache/entry['path']).resolve()
            if not path.is_relative_to(cache) or digest(path) != entry['sha256']:
                raise ValueError('AMASS cache file changed: '+entry['path'])
        result['checks']['input_hashes'] = True
        candidates = []
        for path in output.glob('epoch_*.pt'):
            match = re.fullmatch(r'epoch_([0-9]+)\.pt', path.name)
            if match and after_epoch < int(match[1]) <= plan['total_epochs']:
                candidates.append((int(match[1]), path))
        # Missing reports at walltime can leave a valid saved model whose evaluation
        # did not finish; that epoch is deliberately not eligible for continuation.
        complete = []
        for epoch, path in sorted(candidates):
            try:
                row = epoch_report(output, epoch, partition, style)
            except FileNotFoundError:
                result.setdefault('incomplete_epochs', []).append(epoch); continue
            result['epochs'].append(row); complete.append((epoch, path))
        if not complete:
            raise ValueError('No newly completed checkpoint with both development reports')
        if result['job_state'] == 'COMPLETED' and result.get('incomplete_epochs'):
            raise ValueError('Completed job has incomplete epoch evaluation')
        epoch, path = complete[-1]
        if [r['epoch'] for r in result['epochs']] != list(range(after_epoch+1, epoch+1)):
            raise ValueError('Gap in complete epoch reports')
        saved = torch.load(path, map_location='cpu', weights_only=False)
        for key in ('config', 'objective', 'joint_protocol', 'dataset_sha256', 'data_protocol_sha256', 'parents', 'joint_names', 'holdout_styles'):
            if saved[key] != base[key]:
                raise ValueError('Checkpoint provenance/configuration changed: '+key)
        if saved['epoch']+1 != epoch or saved['diagnostic_only'] or saved['step'] != base['step']*epoch/plan['original_start_epoch']:
            raise ValueError('Checkpoint epoch/update count or diagnostic flag invalid')
        if saved['joint_protocol']['partition_sha256'] != identity(partition) or saved['data_protocol_sha256'] != identity(style):
            raise ValueError('Checkpoint protocol binding differs')
        if not all(torch.isfinite(v).all().item() for v in saved['model'].values() if torch.is_tensor(v)):
            raise ValueError('Nonfinite model state')
        if not saved['optimizer']['state'] or not all(torch.isfinite(v).all().item() for s in saved['optimizer']['state'].values() for v in s.values() if torch.is_tensor(v)):
            raise ValueError('Nonfinite or empty optimizer state')
        if any(int(s['step']) != saved['step'] for s in saved['optimizer']['state'].values()):
            raise ValueError('Optimizer step does not match checkpoint updates')
        if not all(k in saved for k in ('torch_rng','numpy_rng','python_rng','cuda_rng')):
            raise ValueError('Missing resume RNG state')
        result['checks'].update(checkpoint=True, model_finite=True, optimizer_finite=True,
                                development_reports=True, development_probe_membership=True,
                                progress=True)
        result['candidate'] = dict(epoch=epoch, step=saved['step'], path=str(path), sha256=digest(path))
        result['checks']['eligible_terminal_state'] = result['job_state'] in {'COMPLETED','TIMEOUT'}
        if result['job_state'] == 'COMPLETED' and result['exit_code'] != '0:0':
            result['checks']['eligible_terminal_state'] = False
        result['resume_ready'] = all(result['checks'].values())
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError, ImportError) as error:
        result['errors'].append(str(error)); result['resume_ready'] = False
    return result


def walltime(seconds):
    days, rem = divmod(seconds, 86400); hours, rem = divmod(rem, 3600); minutes, secs = divmod(rem, 60)
    return f'{days}-{hours:02d}:{minutes:02d}:{secs:02d}'


def training_script(plan, request, checkpoint):
    args = [plan['python'], '-m', 'walk_like_that.train_diffusion', '--data', plan['style_data'],
            '--data-manifest', plan['data_manifest'], '--amass-protocol', plan['amass_protocol'],
            '--amass-data-path', plan['amass_data'], '--dataset-sampling-mode', 'balanced',
            '--amass-ratio', '0.5', '--amass-stride', '10', '--output', plan['output'],
            '--config', plan['config'], '--device', 'cuda', '--epochs', str(plan['total_epochs']),
            '--epochs-per-invocation', str(request['epochs_per_invocation']), '--resume', str(checkpoint),
            '--keep-epoch-checkpoints', '--preview-every', '1', '--preview-styles',
            'Neutral', 'Zombie', 'Aeroplane', 'Dinosaur', '--preview-seconds', '3',
            '--wandb', '--wandb-project', 'walk-like-that',
            '--wandb-name', 'cross-amass-v3-resume', '--wandb-log-every', '50']
    # The supervisor rechecks hashes before submission; trainer checks resume
    # provenance again after allocation. No model-authored command is executed.
    return '\n'.join(['#!/usr/bin/env bash', 'set -euo pipefail', 'cd '+shlex.quote(plan['source']),
        'export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"',
        'export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=4',
        'export PYTHONUNBUFFERED=1 MPLBACKEND=Agg',
        'export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/wlt-campaign-${SLURM_JOB_ID}"',
        shlex.join(args), ''])


def submit(plan, request, runner=run, observer=observe):
    rid = request['id']
    if not isinstance(rid, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', rid):
        raise ValueError('Invalid submission request ID')
    count = request['epochs_per_invocation']; seconds = request['walltime_seconds']
    epoch = request['reviewed_epoch']
    if type(epoch) is not int or type(count) is not int or type(seconds) is not int:
        raise ValueError('Integer epoch, count and walltime required')
    if not 1 <= count <= plan['total_epochs']-epoch or not 1 <= seconds <= min(172800, plan['max_walltime_seconds']):
        raise ValueError('Submission exceeds authorized schedule/walltime')
    root = Path(plan['log_root'])/'campaign_requests'; root.mkdir(parents=True, exist_ok=True)
    with (root/'submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        folder = root/rid; receipt_path = folder/'receipt.json'
        request_hash = identity(dict(plan=plan, request=request))
        if folder.exists():
            if not receipt_path.exists():
                raise RuntimeError('Ambiguous existing request directory; reconciliation required')
            receipt = read(receipt_path)
            if receipt['request_sha256'] != request_hash:
                raise ValueError('Request ID reused with different contents')
            # INTENT/AMBIGUOUS are never retried. Only a receipt with parsed job ID
            # is a successful idempotent return.
            if receipt.get('status') != 'SUBMITTED':
                raise RuntimeError('Submission intent exists without confirmed job ID; reconcile Slurm by unique job name')
            return receipt
        # Protect against a new request ID trying to reuse a previously submitted checkpoint.
        for existing in root.glob('*/receipt.json'):
            receipt = read(existing)
            if receipt.get('reviewed_sha256') == request['reviewed_sha256']:
                raise RuntimeError('This reviewed checkpoint already has a submission intent')
        status = observer(plan, request['reviewed_job'], request.get('after_epoch', plan['original_start_epoch']), runner=runner)
        if status['active'] or not status.get('resume_ready'):
            raise ValueError('Prior training job is active or evidence checks failed')
        candidate = status['candidate']
        if candidate['epoch'] != epoch or candidate['sha256'] != request['reviewed_sha256']:
            raise ValueError('Reviewed checkpoint no longer matches current evidence')
        # Also reject another allocation in this frozen source directory.
        for line in runner(['squeue', '--me', '--noheader', '--format=%i|%Z']).splitlines():
            fields = line.strip().split('|', 1)
            if len(fields) == 2 and fields[1] == plan['source']:
                raise ValueError('Another job uses the campaign source directory')
        folder.mkdir()
        script = folder/'train.slurm'; script.write_text(training_script(plan, request, candidate['path']))
        job_name = 'wlt-campaign-'+rid[-40:]
        receipt = dict(status='INTENT', request_sha256=request_hash, request=request,
                       reviewed_sha256=request['reviewed_sha256'], job_name=job_name,
                       at=datetime.now(timezone.utc).isoformat(), script_sha256=digest(script))
        atomic_json(receipt_path, receipt)
        command = ['sbatch', '--parsable', '--job-name='+job_name, '--partition=gpu',
                   '--nodes=1', '--ntasks=1', '--cpus-per-task=4', '--gres=gpu:v100:1', '--mem=32G',
                   '--time='+walltime(seconds), '--chdir='+plan['source'],
                   '--output='+str(folder/'training_%j.log'), str(script)]
        try:
            stdout = runner(command).strip(); job = stdout.split(';',1)[0]
            if not re.fullmatch('[0-9]+', job):
                raise RuntimeError('Unparseable sbatch receipt')
        except Exception as error:
            receipt.update(status='AMBIGUOUS', error=type(error).__name__)
            atomic_json(receipt_path, receipt)
            raise RuntimeError('Submission may have occurred; reconcile unique job name '+job_name) from error
        receipt.update(status='SUBMITTED', job_id=job, checkpoint=candidate,
                       start_epoch=epoch+1, stop_epoch=epoch+count, walltime_seconds=seconds)
        atomic_json(receipt_path, receipt)
        return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    o = sub.add_parser('observe'); o.add_argument('--plan', required=True)
    o.add_argument('--job', required=True); o.add_argument('--after-epoch', type=int, required=True)
    s = sub.add_parser('submit'); s.add_argument('--plan', required=True); s.add_argument('--request', required=True)
    args = p.parse_args(); plan = read(args.plan)
    value = (observe(plan, args.job, args.after_epoch) if args.command == 'observe'
             else submit(plan, read(args.request)))
    print(json.dumps(value, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
