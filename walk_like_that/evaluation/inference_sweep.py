"""Paired inference-only attention sweep with explicit rollout quality gates."""
import argparse
import itertools
import json
from pathlib import Path
import pickle

import numpy as np

from .benchmark import digest, evaluate, macro_mean, validate_manifest
from ..train_diffusion import load_checkpoint
from ..utils.experiment import ExperimentLogger, add_wandb_arguments, pop_wandb_options


SETTINGS = list(itertools.product((0., 1., 2., 4.), (0., -1., -2.)))


def setting_name(style, past):
    return f'style_{style:g}_past_{past:g}'


def select_setting(reports, settings=None):
    settings = SETTINGS if settings is None else settings
    if set(reports) != {setting_name(s,p) for s,p in settings}:
        raise ValueError('Incomplete attention grid')
    baseline = reports[setting_name(2., -1.)]
    manifest = baseline['manifest']
    expected = len(manifest['rollouts'])*len(manifest['seeds'])*len(manifest['commands'])*2
    prefix = 'rollout_eval/heldout/common/'
    primary = prefix+'pose_mean_error_m'
    decisions = {}
    for name, report in reports.items():
        if report['manifest'] != manifest or report['rollout_count'] != expected:
            raise ValueError(f'Incomplete/incompatible sweep result: {name}')
        m, b = report['metrics'], baseline['metrics']
        if not all(np.isfinite(v) for v in m.values()):
            raise ValueError(f'Nonfinite sweep result: {name}')
        gates = {'pose_improves_15_percent': m[primary] <= .85*b[primary]}
        for key in ('position_drift_m', 'yaw_error_rad', 'ankle_sliding_proxy_mps', 'bone_length_error_m'):
            gates[key] = m[prefix+key] <= 1.1*b[prefix+key]
        gates['contact_retained'] = m[prefix+'ankle_contact_fraction'] >= b[prefix+'ankle_contact_fraction']-.05
        for style in manifest['holdout_styles']:
            def score(r):
                return macro_mean([x for x in r['rollouts'] if x['style']==style and x['history']=='common'], 'pose_mean_error_m')
            gates[f'{style}_does_not_worsen'] = score(report) <= score(baseline)
        decisions[name] = dict(eligible=all(gates.values()), gates=gates, pose_mean_error_m=m[primary])
    eligible = [n for n in decisions if decisions[n]['eligible']]
    selected = min(eligible, key=lambda n: decisions[n]['pose_mean_error_m']) if eligible else setting_name(2., -1.)
    return dict(selected=selected, qualified=bool(eligible), comparisons=decisions,
                requires_visual_review=True, caveat='Development proxies on two held-out styles; inspect distortions and transitions.')


def load_inputs(args):
    manifest = json.loads(Path(args['manifest']).read_text())
    if digest(args['data']) != manifest['data_sha256']:
        raise ValueError('Dataset checksum differs from manifest')
    checksum = digest(args['checkpoint'])
    if args.get('expected_sha256') and checksum != args['expected_sha256']:
        raise ValueError('Checkpoint checksum differs from approved source')
    with open(args['data'], 'rb') as handle:
        data = pickle.load(handle)
    model, diffusion, saved = load_checkpoint(args['checkpoint'], args['device'])
    validate_manifest(data, model.config, manifest)
    if saved['parents'] != data['parent_indices'] or saved['joint_names'] != data['joint_names'] or sorted(saved['holdout_styles']) != sorted(data['holdout_styles']):
        raise ValueError('Checkpoint skeleton/split differs')
    provenance = dict(checkpoint=str(args['checkpoint']), checkpoint_sha256=checksum,
                      epoch=saved['epoch']+1, dataset_sha256=manifest['data_sha256'],
                      manifest_sha256=digest(args['manifest']))
    return model, diffusion, data, manifest, provenance


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    for name in ('data', 'manifest', 'checkpoint', 'output'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--expected-sha256')
    parser.add_argument('--device', default='cpu')
    add_wandb_arguments(parser)
    args = vars(parser.parse_args())
    return args, pop_wandb_options(args)


def main():
    args, options = arguments(__doc__)
    model, diffusion, data, manifest, provenance = load_inputs(args)
    output = Path(args['output']); output.mkdir(parents=True, exist_ok=True)
    reports = {}
    with ExperimentLogger(options, output, 'attention-sweep', {**provenance, 'settings': SETTINGS}) as logger:
        for index, (style, past) in enumerate(SETTINGS):
            name = setting_name(style, past)
            folder = output/name
            report = evaluate(model, diffusion, data, manifest, folder, video=True,
                              rollout_only=True, style_weight=style, past_weight=past)
            report.update(provenance=provenance, wandb=logger.metadata)
            (folder/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
            reports[name] = report
            logger.log({**report['metrics'], 'bias/style':style, 'bias/past':past}, index)
            logger.video(f'preview/{name}', folder/'rollouts.gif', index)
            print(f'Completed {index+1}/{len(SETTINGS)}: {name}', flush=True)
        decision = select_setting(reports)
        decision.update(provenance=provenance, wandb=logger.metadata, settings_completed=len(reports))
        (output/'decision.json').write_text(json.dumps(decision, indent=2, allow_nan=False))
        logger.log({'selection/qualified':int(decision['qualified']), 'selection/setting':decision['selected']}, len(SETTINGS))
        print(json.dumps(decision, indent=2))


if __name__ == '__main__':
    main()
