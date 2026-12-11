"""Post-hoc style SLERP diagnostics: fixed-history grid and directional sweeps."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import torch

from ..demo import motion_features
from ..train_diffusion import load_checkpoint
from ..data.motion_repr import heading
from ..inference.rollout import rollout
from ..inference.style_interpolation import slerp
from .training_preview import render_comparison

WEIGHTS = (0., .25, .5, .65, .75, .8, .85, .9, 1.)
CASES = [('Aeroplane', 'Dinosaur', suffix) for suffix in ('FW', 'SW', 'TR1')] + [
    ('Aeroplane', 'Zombie', 'FW'), ('Dinosaur', 'Zombie', 'FW')]


def select_clip(data, style, suffix):
    return next(m for m in data['motions'] if m['style_name'] == style
                and Path(m['filename']).stem == f'{style}_{suffix}')


def posture(features, layout, names):
    """Measurements in metres/degrees; heading-local poses for shape comparisons."""
    _, root_rotation, _, positions, _ = layout.split(features)
    yaw = heading(root_rotation).cpu().numpy()
    pos = positions.cpu().numpy()
    local = pos-pos[:, :1]
    x, y = local[..., 0].copy(), local[..., 1].copy()
    local[..., 0] = np.cos(yaw)[:, None]*x+np.sin(yaw)[:, None]*y
    local[..., 1] = -np.sin(yaw)[:, None]*x+np.cos(yaw)[:, None]*y
    index = {name: i for i, name in enumerate(names)}
    torso = local[:, index['Neck']]
    knees = []
    for side in ('Left', 'Right'):
        a = local[:, index[side+'Hip']]-local[:, index[side+'Knee']]
        b = local[:, index[side+'Ankle']]-local[:, index[side+'Knee']]
        cosine = (a*b).sum(-1)/(np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1)).clip(1e-8)
        knees.append(180-np.degrees(np.arccos(cosine.clip(-1, 1))))
    wrists = local[:, [index['LeftWrist'], index['RightWrist']]]
    values = dict(pelvis_height_m=pos[:, 0, 2],
        wrist_separation_m=np.linalg.norm(wrists[:, 0]-wrists[:, 1], axis=-1),
        wrist_forward_m=wrists[..., 0].mean(-1),
        torso_forward_lean_deg=np.degrees(np.arctan2(torso[:, 0], torso[:, 2])),
        knee_flexion_deg=np.mean(knees, axis=0))
    return pos, local, values


def save_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def run(checkpoint, data_path, output, device='cpu', seconds=4., seed=2026):
    torch.set_num_threads(2)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    model, diffusion, saved = load_checkpoint(checkpoint, device)
    model.eval()
    with open(data_path, 'rb') as handle:
        data = pickle.load(handle)
    assert data['joint_names'] == saved['joint_names'] and data['parent_indices'] == saved['parents']
    c, layout = model.config, model.layout
    frames = round(seconds*c.fps)
    if frames <= c.fps:
        raise ValueError('Need more than one second per hold')
    neutral = select_clip(data, 'Neutral', 'FW')
    initial = motion_features(neutral, saved['parents'], start=len(neutral['global_root_positions'])//2,
                              length=c.past_frames, anchor=c.past_frames-1).to(device)
    command = torch.tensor([.8, 0., 0.], device=device).repeat(frames, 1)
    manifest = dict(checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        epoch=saved['epoch']+1, weights=WEIGHTS, seconds_per_hold=seconds, warmup_seconds=seconds,
        metric_skip_seconds=1, seed=seed, command=[.8, 0., 0.],
        attention=[2., -1.], neutral_history=neutral['filename'],
        neutral_history_start=len(neutral['global_root_positions'])//2,
        purpose='Post-hoc interpolation diagnosis, not held-out model selection or memorization proof',
        noise='Reset same seed before every scored hold, both directions and every independent weight', cases=[])
    all_rows = []
    with torch.inference_mode():
        for a, b, suffix in CASES:
            case = f'{a}_{b}_{suffix}'
            directory = out/case; directory.mkdir()
            refs, sources = [], []
            for style in (a, b):
                motion = select_clip(data, style, suffix)
                start = (len(motion['global_root_positions'])-c.style_max)//2
                refs.append(motion_features(motion, saved['parents'], start=start, length=c.style_max).to(device))
                sources.append(dict(style=style, filename=motion['filename'], start=start, length=c.style_max))
            la, lb = [model.encode_style(r[None]) for r in refs]
            case_info = dict(id=case, references=sources,
                latent_cosine=float((la*lb).sum()), latent_angle_deg=float(torch.acos((la*lb).sum().clamp(-1, 1))*180/torch.pi))
            manifest['cases'].append(case_info)
            (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
            print('Generating', case, flush=True)
            clips, summaries, poses = {}, [], {}
            for mode, indices in [('independent', range(len(WEIGHTS))),
                                  ('forward', range(len(WEIGHTS))),
                                  ('reverse', range(len(WEIGHTS)-1, -1, -1))]:
                state = {}
                if mode != 'independent':
                    endpoint = la if mode == 'forward' else lb
                    torch.manual_seed(seed-1)
                    rollout(model, diffusion, initial, refs[0], command,
                            latent_schedule=lambda _: endpoint, state=state)
                for i in indices:
                    weight = WEIGHTS[i]
                    latent = slerp(la, lb, weight)
                    assert torch.isfinite(latent).all() and torch.allclose(latent.norm(dim=-1), torch.ones(1, device=device), atol=1e-5)
                    torch.manual_seed(seed)
                    result = rollout(model, diffusion, initial, refs[0], command,
                        latent_schedule=lambda _: latent, state={} if mode == 'independent' else state)
                    if not torch.isfinite(result['features']).all():
                        raise ValueError('Nonfinite generation')
                    positions, local, metrics = posture(result['features'], layout, saved['joint_names'])
                    metrics['command_position_error_cm'] = (result['features'][:, :2]-result['command_trajectory'][:, :2]).norm(dim=-1).cpu().numpy()*100
                    key = f'{mode}_{i:02d}'
                    np.savez_compressed(directory/(key+'.npz'),
                        **{k: v.cpu().numpy() for k, v in result.items()}, local_positions=local,
                        latent=latent.cpu().numpy(), weight=weight, parents=saved['parents'], joint_names=saved['joint_names'])
                    save_csv(directory/(key+'.csv'), [dict(frame=j, seconds=j/c.fps,
                        **{k: float(v[j]) for k, v in metrics.items()}) for j in range(frames)])
                    row = dict(case=case, mode=mode, weight=weight)
                    for name, values in metrics.items():
                        row[name] = float(values[c.fps:].mean())
                        row[name+'_std'] = float(values[c.fps:].std())
                    summaries.append(row); clips[mode, i] = positions
                    poses[mode, i] = local[c.fps:].mean(axis=0)
            # Position-based resemblance is diagnostic, not a probability of style B.
            origin, destination = poses['independent', 0], poses['independent', len(WEIGHTS)-1]
            axis = destination-origin
            denominator = float((axis*axis).sum())
            for row in summaries:
                i = WEIGHTS.index(row['weight'])
                pose = poses[row['mode'], i]
                row['endpoint_projection'] = float(((pose-origin)*axis).sum()/denominator) if denominator > 1e-10 else None
                row['mean_pose_distance_A_m'] = float(np.linalg.norm(pose-origin, axis=-1).mean())
                row['mean_pose_distance_B_m'] = float(np.linalg.norm(pose-destination, axis=-1).mean())
                row['forward_reverse_mean_pose_gap_m'] = float(np.linalg.norm(poses['forward', i]-poses['reverse', i], axis=-1).mean())
            save_csv(directory/'summary.csv', summaries); all_rows.extend(summaries)
            make_plots(directory, summaries, a, b)
            print('Rendering', case, flush=True)
            titles = [f'{b} {w:.0%} / {a} {1-w:.0%}' for w in WEIGHTS]
            render_comparison([[clips['independent', i] for i in range(j, j+3)] for j in (0, 3, 6)],
                [titles[j:j+3] for j in (0, 3, 6)], saved['parents'], directory/'independent.gif', c.fps,
                f'{a} → {b} ({suffix}) | identical Neutral history/noise | 0.8 m/s')
            # Same weight across rows; play each hold forward in time, not reversed.
            selected = [2, 4, 5, 6, 8]
            render_comparison([[clips[mode, i] for i in selected] for mode in ('forward', 'reverse')],
                [[f'{mode}: {b} {WEIGHTS[i]:.0%}' for i in selected] for mode in ('forward', 'reverse')],
                saved['parents'], directory/'history_comparison.gif', c.fps,
                f'{a} → {b} ({suffix}) | top: A→B history; bottom: B→A history | each hold {seconds:g}s')
            render_comparison([[layout.split(r)[3].cpu().numpy() for r in refs]],
                [[f'{a}: {suffix} reference', f'{b}: {suffix} reference']], saved['parents'],
                directory/'references.gif', c.fps, 'Actual conditioning windows (separate gait phases)')
            save_csv(out/'summary.csv', all_rows)
            print('Finished', case, flush=True)
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    print('Complete:', out, flush=True)


def make_plots(directory, rows, a, b):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(12, 7)); FigureCanvasAgg(fig)
    keys = ['pelvis_height_m', 'wrist_separation_m', 'torso_forward_lean_deg',
            'knee_flexion_deg', 'endpoint_projection', 'forward_reverse_mean_pose_gap_m']
    for n, key in enumerate(keys):
        ax = fig.add_subplot(2, 3, n+1)
        for mode in ('independent', 'forward', 'reverse'):
            values = sorted((r for r in rows if r['mode'] == mode), key=lambda r: r['weight'])
            ax.plot([r['weight'] for r in values], [r[key] for r in values], marker='.', label=mode)
        ax.set_title(key.replace('_', ' '), fontsize=9); ax.set_xlabel(f'{b} weight'); ax.grid(alpha=.2)
    fig.axes[0].legend(fontsize=8)
    fig.suptitle(f'{a} ↔ {b} | mean after first second of each hold; one fixed noise seed')
    fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(directory/'diagnostics.png'); fig.clear()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True); p.add_argument('--data', required=True)
    p.add_argument('--output', required=True); p.add_argument('--device', default='cpu')
    p.add_argument('--seconds', type=float, default=4.); p.add_argument('--seed', type=int, default=2026)
    args = p.parse_args()
    run(args.checkpoint, args.data, args.output, args.device, args.seconds, args.seed)


if __name__ == '__main__':
    main()
