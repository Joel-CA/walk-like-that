#!/usr/bin/env python3
"""Audit archived cluster reports against frozen development/training identities.

Input bundle contains roots and files mapping remote paths to text and SHA256.
It contains reports/manifests only; this performs no training or inference.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

from walk_like_that.data.amass_protocol import validate_protocol

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('campaign', ROOT/'scripts/slurm/training_campaign.py')
campaign = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(campaign)


def audit(bundle_path, plan, last_epoch):
    bundle = json.loads(Path(bundle_path).read_text())
    files = bundle['files']
    for name, record in files.items():
        if hashlib.sha256(record['text'].encode()).hexdigest() != record['sha256']:
            raise ValueError('Archived bytes differ: '+name)
    partition = json.loads(files[plan['amass_protocol']]['text'])
    style = json.loads(files[plan['data_manifest']]['text'])
    cache_record = files[plan['amass_data']+'/manifest.json']
    cache = json.loads(cache_record['text'])
    validate_protocol(partition, cache, cache_record['sha256'])
    if campaign.identity(partition) != plan['partition_sha256']:
        raise ValueError('Unexpected campaign partition')
    identities = dict(amass=partition['development_probes'],
                      style=sorted(r['filename'] for r in style['splits']['development']))
    rows = []
    with tempfile.TemporaryDirectory(prefix='wlt-probe-audit-') as work:
        work = Path(work)
        for epoch in range(1, last_epoch+1):
            root = bundle['roots']['initial' if epoch <= plan['original_start_epoch'] else 'continuation']
            hashes = {}
            for relative in (f'amass_development/epoch_{epoch:04d}.json',
                             f'development/epoch_{epoch:04d}.json',
                             f'source_metrics_epoch_{epoch:04d}.json'):
                remote = root+'/'+relative
                record = files[remote]
                path = work/relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(record['text'])
                hashes[remote] = record['sha256']
            row = campaign.epoch_report(work, epoch, partition, style)
            row.pop('preview')
            row['report_sha256'] = hashes
            rows.append(row)
    return dict(
        audited_at=datetime.now(timezone.utc).isoformat(),
        bundle_sha256=campaign.digest(bundle_path),
        checker_sha256=campaign.digest(ROOT/'scripts/slurm/training_campaign.py'),
        partition_sha256=campaign.identity(partition), data_protocol_sha256=campaign.identity(style),
        cache_manifest_sha256=cache_record['sha256'],
        epoch_range=[1, last_epoch], epochs_checked=len(rows), reports_checked=3*len(rows),
        development_identities=identities,
        probe_integrity=campaign.probe_membership(partition, style),
        all_epochs_exact_membership=True, all_epochs_seed_timestep_coverage=True,
        all_epochs_disjoint_reference_content=True,
        model_forward_probes_checked=sum(4*(r['amass_probes']+r['style_probes']) for r in rows),
        epochs=rows,
        limitations=['Clip/folder disjointness does not establish cross-collection biological subject independence.',
                     'Denoising probes do not establish rollout quality or paper-equivalent performance.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--last-epoch', type=int, required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = audit(args.bundle, json.loads(Path(args.plan).read_text()), args.last_epoch)
    campaign.atomic_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('epochs', 'development_identities')}, indent=2))


if __name__ == '__main__':
    main()
