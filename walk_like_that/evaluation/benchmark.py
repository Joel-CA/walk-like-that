"""Fixed, paired denoising and multi-seed autoregressive evaluation.

Held-out styles are validation styles once these results inform model selection.
Seen-style samples are diagnostics, not an unseen test set. Pose/contact statistics
are explicitly proxies, not a trained style classifier or physical heel contacts.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import pickle
import random

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from ..data.motion_repr import heading, yaw_matrix
from ..demo import motion_features
from ..inference.rollout import rollout, command_trajectory
from .training_preview import select_motion, render_comparison
from .kinematic_metrics import rollout_metrics


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_checkpoint_split(saved, data):
    """An empty all-style holdout must not bypass a legacy holdout mismatch."""
    if (saved['parents'] != data['parent_indices']
            or saved['joint_names'] != data['joint_names']
            or 'holdout_styles' not in saved
            or sorted(saved['holdout_styles']) != sorted(data['holdout_styles'])):
        raise ValueError('Checkpoint skeleton or holdout split differs')


@contextmanager
def evaluation_state(model):
    was_training = model.training
    py_state, np_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        model.eval()
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            yield
    finally:
        model.train(was_training)
        random.setstate(py_state)
        np.random.set_state(np_state)


def make_manifest(data, config, data_sha256, windows=8, seeds=(101, 202, 303), seconds=10.):
    if windows < 1 or not seeds or seconds <= 0:
        raise ValueError('Positive window count/duration and nonempty seeds required')
    heldout = list(data['holdout_styles'])
    if len(heldout) < 2:
        raise ValueError('At least two held-out styles are required for reference swaps')
    seen = [s for s in ('Neutral', 'Zombie', 'Chicken', 'Old') if s in data['styles'] and s not in heldout]
    if len(seen) < 2:
        seen = [s for s in data['styles'] if s not in heldout][:4]
    if len(seen) < 2:
        raise ValueError('At least two seen styles are required')
    rng = np.random.default_rng(90421)
    rows = []
    for motion in sorted(data['motions'], key=lambda m: m['filename']):
        style = motion['style_name']
        if style not in heldout+seen:
            continue
        n = len(motion['global_root_positions'])
        content = config.past_frames+config.future_frames
        if n < content+config.style_max:
            continue
        count = windows if style in heldout else max(2, windows//2)
        for wi, start in enumerate(np.linspace(0, n-content, count, dtype=int)):
            length = (config.style_min, (config.style_min+config.style_max)//2, config.style_max)[wi % 3]
            choices = np.arange(n-length+1)
            choices = choices[(choices+length <= start) | (choices >= start+content)]
            ref = int(rng.choice(choices))
            rows.append(dict(id=len(rows), filename=motion['filename'], style=style,
                             split='heldout' if style in heldout else 'seen', start=int(start),
                             reference_start=ref, reference_length=length))
    for row in rows:
        others = [r['id'] for r in rows if r['split']==row['split'] and r['style']!=row['style']]
        row['swapped_id'] = others[row['id'] % len(others)]
    rollout_rows = []
    for style in seen[:2]+heldout:
        motion = select_motion(data, style)
        n = len(motion['global_root_positions'])
        length = min(config.style_max, n-config.past_frames)
        if length < config.style_min:
            raise ValueError(f'Insufficient rollout reference: {style}')
        for fraction in (.2, .65):
            start = int((n-length-config.past_frames)*fraction)
            rollout_rows.append(dict(filename=motion['filename'], style=style,
                                     split='heldout' if style in heldout else 'seen',
                                     reference_start=start, reference_length=length,
                                     history_start=start+length))
    common = select_motion(data, 'Neutral' if 'Neutral' in seen else seen[0])
    return dict(version=1, data_sha256=data_sha256, fps=config.fps,
                past_frames=config.past_frames, future_frames=config.future_frames,
                diffusion_steps=config.diffusion_steps, seeds=list(seeds), seconds=seconds,
                holdout_styles=heldout, seen_styles=seen, windows=rows, rollouts=rollout_rows,
                common_history=dict(filename=common['filename'], start=len(common['global_root_positions'])//2),
                commands={'straight':[.8, 0., 0.], 'turn':[.8, 0., .3]},
                primary_history_weights={'history':.85, 'no_history':.15})


def validate_manifest(data, config, manifest):
    for field in ('fps', 'past_frames', 'future_frames', 'diffusion_steps'):
        if manifest[field] != getattr(config, field):
            raise ValueError(f'Benchmark configuration mismatch: {field}')
    if sorted(manifest['holdout_styles']) != sorted(data['holdout_styles']):
        raise ValueError('Benchmark holdout split differs')
    motions = {m['filename']: m for m in data['motions']}
    if len(motions) != len(data['motions']):
        raise ValueError('Benchmark requires unique motion filenames')
    rows = manifest['windows']
    if not rows or [r['id'] for r in rows] != list(range(len(rows))):
        raise ValueError('Benchmark sample IDs must be contiguous')
    for row in rows:
        motion = motions[row['filename']]
        n = len(motion['global_root_positions'])
        a, b = row['start'], row['reference_start']
        end, rend = a+config.past_frames+config.future_frames, b+row['reference_length']
        if not (0 <= a < end <= n and 0 <= b < rend <= n and (rend <= a or end <= b)):
            raise ValueError('Reference/content windows overlap or are out of bounds')
        split = 'heldout' if motion['style_name'] in data['holdout_styles'] else 'seen'
        other = rows[row['swapped_id']]
        if row['style'] != motion['style_name'] or row['split'] != split:
            raise ValueError('Window split/style mismatch')
        if other['split'] != split or other['style'] == row['style']:
            raise ValueError('Swapped reference must be another style in the same split')
    return motions


def macro_mean(rows, key):
    """Equal weight per style, then clip; avoid long-clip/style dominance."""
    clips = defaultdict(list)
    for r in rows:
        clips[(r['style'], r['filename'])].append(r[key])
    styles = defaultdict(list)
    for (style, _), values in clips.items():
        styles[style].append(float(np.mean(values)))
    return float(np.mean([np.mean(v) for v in styles.values()]))


def summarize(denoising, rollouts, manifest):
    metrics, clip_scores = {}, []
    weights = manifest['primary_history_weights']
    for split in ('heldout', 'seen'):
        rows = [r for r in denoising if r['split']==split]
        if denoising and not rows:
            raise ValueError(f'No {split} benchmark samples')
        if rows:
            score = 0.
            for history, weight in weights.items():
                selected = [r for r in rows if r['history']==history]
                for condition in ('matched', 'swapped'):
                    subset = [r for r in selected if r['condition']==condition]
                    metrics[f'validation/{split}/{history}/{condition}_mse'] = macro_mean(subset, 'mse')
                    for t in range(manifest['diffusion_steps']):
                        metrics[f'validation/{split}/t{t}/{history}/{condition}_mse'] = macro_mean(
                            [r for r in subset if r['t']==t], 'mse')
                score += weight*metrics[f'validation/{split}/{history}/matched_mse']
            metrics[f'validation/{split}/weighted_mse'] = score
            for filename in sorted({r['filename'] for r in rows}):
                subset = [r for r in rows if r['filename']==filename and r['condition']=='matched']
                value = sum(w*np.mean([r['mse'] for r in subset if r['history']==mode]) for mode,w in weights.items())
                clip_scores.append(dict(split=split, style=subset[0]['style'], filename=filename, mse=float(value)))
        for history in ('matched', 'common'):
            selected = [r for r in rollouts if r['split']==split and r['history']==history]
            if selected:
                for key in selected[0]['kinematic_metrics']:
                    metrics[f'rollout_eval/{split}/{history}/{key}'] = macro_mean(selected, key)
    return metrics, clip_scores


def _evaluate(model, diffusion, data, manifest, output, batch_size=32, video=False,
              rollout_only=False, style_weight=2., past_weight=-1.):
    c, layout = model.config, model.layout
    device = next(model.parameters()).device
    motions = validate_manifest(data, c, manifest)
    rows = manifest['windows']
    denoising = []
    if not rollout_only:
        past, target, references = [], [], []
        for row in rows:
            motion = motions[row['filename']]
            content = motion_features(motion, data['parent_indices'], start=row['start'],
                                      length=c.past_frames+c.future_frames, anchor=c.past_frames-1)
            past.append(content[:c.past_frames]); target.append(content[c.past_frames:])
            references.append(motion_features(motion, data['parent_indices'], start=row['reference_start'],
                                             length=row['reference_length']))
        latents = []
        for start in range(0, len(rows), batch_size):
            refs = references[start:start+batch_size]
            lengths = torch.tensor([len(r) for r in refs], device=device)
            padded = pad_sequence(refs, batch_first=True).to(device)
            mask = torch.arange(padded.shape[1], device=device)[None] >= lengths[:,None]
            latents.append(model.encode_style(padded, mask))
        latents = torch.cat(latents)
        for seed in manifest['seeds']:
            generator = torch.Generator().manual_seed(seed)
            # Generate on CPU so inputs are shared across CPU/GPU hardware.
            noise = torch.randn(len(rows), c.future_frames, layout.dim, generator=generator)
            for start in range(0, len(rows), batch_size):
                sample_rows = rows[start:start+batch_size]
                p = torch.stack(past[start:start+batch_size]).to(device)
                y = torch.stack(target[start:start+batch_size]).to(device)
                yaw = heading(layout.split(y)[1])
                trajectory = torch.cat((y[..., :2], yaw.sin()[...,None], yaw.cos()[...,None]), -1)
                for t in range(c.diffusion_steps):
                    times = torch.full((len(y),), t, dtype=torch.long, device=device)
                    noisy = diffusion.q_sample(y/model.scale, times, noise[start:start+len(y)].to(device))
                    for history in ('history', 'no_history'):
                        for condition in ('matched', 'swapped'):
                            ids = [r['id'] if condition=='matched' else r['swapped_id'] for r in sample_rows]
                            pred = model(noisy, times, p, trajectory, latent=latents[ids],
                                         mask_past=history=='no_history')*model.scale
                            if not torch.isfinite(pred).all():
                                raise FloatingPointError('Nonfinite denoising prediction')
                            error = (pred-y).square().mean((1,2)).cpu().tolist()
                            for row, value in zip(sample_rows, error):
                                denoising.append({**row, 'seed':seed, 't':t, 'history':history,
                                                  'condition':condition, 'mse':value})
            print(f'Denoising seed {seed} complete ({len(rows)} windows, all timesteps)', flush=True)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    (output/'denoising.json').write_text(json.dumps(denoising))
    common_spec = manifest['common_history']
    common = motion_features(motions[common_spec['filename']], data['parent_indices'],
                             start=common_spec['start'], length=c.past_frames, anchor=c.past_frames-1).to(device)
    rollouts, pictures, titles = [], [[], []], [[], []]
    for ri, row in enumerate(manifest['rollouts']):
        motion = motions[row['filename']]
        reference = motion_features(motion, data['parent_indices'], start=row['reference_start'],
                                    length=row['reference_length']).to(device)
        matched = motion_features(motion, data['parent_indices'], start=row['history_start'],
                                  length=c.past_frames, anchor=c.past_frames-1).to(device)
        ref_pos = layout.split(reference)[3]
        offsets = torch.as_tensor(motion['offsets'], device=device)
        for seed in manifest['seeds']:
            for command_name, command in manifest['commands'].items():
                commands = torch.tensor(command, device=device).repeat(round(manifest['seconds']*c.fps),1)
                expected = command_trajectory(commands, c.fps)
                for history_name, history in (('matched', matched), ('common', common)):
                    torch.manual_seed(seed)
                    result = rollout(model, diffusion, history, reference, commands,
                                     style_weight=style_weight, past_weight=past_weight)
                    f = result['features']
                    if not torch.isfinite(f).all():
                        raise FloatingPointError('Nonfinite autoregressive rollout')
                    root, rot, _, pos, _ = layout.split(f)
                    kin = rollout_metrics(f, reference, expected, layout, offsets,
                                          data['parent_indices'], data['joint_names'], c.fps)
                    record = {**row, 'reference_index':ri, 'seed':seed, 'command':command_name,
                              'history':history_name, **kin, 'kinematic_metrics':list(kin)}
                    rollouts.append(record)
                    label=f'ref{ri}_{command_name}_{history_name}_seed{seed}'
                    np.savez_compressed(output/f'{label}.npz', positions=pos.cpu().numpy(),
                                        root=root.cpu().numpy(), expected=expected.cpu().numpy())
                    if video and ri%2==0 and seed==manifest['seeds'][0] and command_name=='straight' and history_name=='common':
                        count=len(f); r=ref_pos.cpu().numpy()
                        pictures[0].append(np.tile(r,(int(np.ceil(count/len(r))),1,1))[:count])
                        pictures[1].append(pos.cpu().numpy())
                        titles[0].append(f'{row["style"]}: reference (looped)')
                        titles[1].append(f'{row["style"]}: common history')
        print(f'Rollout reference {ri+1}/{len(manifest["rollouts"])} complete', flush=True)
    metrics, clip_scores = summarize(denoising, rollouts, manifest)
    report = dict(metrics=metrics, clip_scores=clip_scores, rollouts=rollouts,
                  denoising_predictions=len(denoising), rollout_count=len(rollouts),
                  manifest=manifest, style_weight=style_weight, past_weight=past_weight,
                  rollout_only=rollout_only, torch_version=torch.__version__,
                  device=str(device), gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None)
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    if video:
        render_comparison(pictures, titles, data['parent_indices'], output/'rollouts.gif', c.fps,
                          '10-second common-history rollouts | seed 101 | 0.8 m/s | references looped')
    return report


def evaluate(model, diffusion, data, manifest, output, batch_size=32, video=False,
             rollout_only=False, style_weight=2., past_weight=-1.):
    with evaluation_state(model):
        return _evaluate(model, diffusion, data, manifest, output, batch_size, video,
                         rollout_only, style_weight, past_weight)


def main():
    from ..train_diffusion import load_checkpoint
    from ..config import Config
    from ..utils.experiment import ExperimentLogger, add_wandb_arguments, pop_wandb_options
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--create-manifest', action='store_true')
    p.add_argument('--checkpoint')
    p.add_argument('--output')
    p.add_argument('--device', default='cpu')
    p.add_argument('--video', action='store_true')
    add_wandb_arguments(p)
    args = vars(p.parse_args()); options = pop_wandb_options(args)
    with open(args['data'], 'rb') as handle:
        data = pickle.load(handle)
    sha = digest(args['data'])
    if args['create_manifest']:
        manifest = make_manifest(data, Config(), sha)
        validate_manifest(data, Config(), manifest)
        Path(args['manifest']).parent.mkdir(parents=True, exist_ok=True)
        Path(args['manifest']).write_text(json.dumps(manifest, indent=2))
        print(f'Manifest: {len(manifest["windows"])} windows, {len(manifest["rollouts"])} rollout references')
        return
    if not args['checkpoint'] or not args['output']:
        p.error('--checkpoint and --output are required for evaluation')
    manifest = json.loads(Path(args['manifest']).read_text())
    if sha != manifest['data_sha256']:
        raise ValueError('Dataset checksum does not match evaluation manifest')
    model, diffusion, saved = load_checkpoint(args['checkpoint'], args['device'])
    validate_checkpoint_split(saved, data)
    config = dict(checkpoint=args['checkpoint'], checkpoint_sha256=digest(args['checkpoint']),
                  epoch=saved['epoch']+1, step=saved['step'], manifest_sha256=digest(args['manifest']))
    with ExperimentLogger(options, args['output'], 'expanded-evaluation', config) as logger:
        report = evaluate(model, diffusion, data, manifest, args['output'], video=args['video'])
        report['checkpoint'] = config; report['wandb'] = logger.metadata
        Path(args['output'], 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        logger.log(report['metrics'], saved['step'])
        if args['video']:
            logger.video('evaluation/long_rollouts', Path(args['output'])/'rollouts.gif', saved['step'])
        print(json.dumps(report['metrics'], indent=2))


if __name__ == '__main__':
    main()
