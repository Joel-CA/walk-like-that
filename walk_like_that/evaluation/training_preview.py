"""Deterministic style probes and reference/generation videos for training.

These are diagnostic samples, not a held-out validation benchmark. The common
history row isolates the style input; the matched history row tests continuation.
"""
import argparse
import json
from pathlib import Path
import pickle

import numpy as np
import torch

from ..data.motion_repr import heading
from ..demo import motion_features
from ..inference.rollout import rollout


DEFAULT_STYLES = ('Neutral', 'Zombie', 'Aeroplane', 'Dinosaur')


def select_motion(data, style):
    choices = [m for m in data['motions'] if m['style_name'] == style]
    if not choices:
        raise ValueError(f'No motion for preview style {style}')
    return next((m for m in choices if Path(m.get('filename', '')).stem.endswith('_FW')), choices[0])


def render_comparison(positions, titles, parents, path, fps, heading_text):
    """Write a headless GIF without switching the interactive viewer's backend."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.animation import FuncAnimation, PillowWriter

    rows, columns = len(positions), len(positions[0])
    figure = Figure(figsize=(3.2*columns, 2.8*rows), dpi=80)
    FigureCanvasAgg(figure)
    figure.suptitle(heading_text, fontsize=10)
    plots = []
    for row in range(rows):
        for col in range(columns):
            ax = figure.add_subplot(rows, columns, row*columns+col+1, projection='3d')
            ax.view_init(elev=15, azim=-65)
            ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), zlim=(0, 2.3))
            ax.set_box_aspect((2.2, 2.2, 2.3))
            ax.set_title(titles[row][col], fontsize=9)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            lines = [ax.plot([], [], [], lw=2)[0] for _ in parents[1:]]
            plots.append((positions[row][col], lines))
    figure.subplots_adjust(top=.91, bottom=.02, left=.02, right=.98, hspace=.12, wspace=.02)

    def draw(frame):
        for poses, lines in plots:
            pose = poses[frame % len(poses)].copy()
            pose[:, :2] -= pose[0, :2]
            for joint, line in enumerate(lines, 1):
                line.set_data_3d(*pose[[parents[joint], joint]].T)
        return [line for _, lines in plots for line in lines]

    frames = min(len(p) for row in positions for p in row)
    # Display at 15 fps for 30 fps data, retaining real-time playback duration.
    stride = max(1, round(fps/15))
    animation = FuncAnimation(figure, draw, frames=range(0, frames, stride), blit=False)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    animation.save(str(path), writer=PillowWriter(fps=fps/stride))
    figure.clear()


@torch.no_grad()
def _preview(model, diffusion, data, directory, epoch, styles, seconds, seed):
    c, layout = model.config, model.layout
    device = next(model.parameters()).device
    parents = data['parent_indices']
    requested = styles if styles is not None else [s for s in DEFAULT_STYLES if s in data['styles']]
    styles = list(requested or data['styles'][:4])
    if not styles or seconds <= 0:
        raise ValueError('Preview requires styles and a positive duration')
    references, past, future, sources = [], [], [], []
    for style in styles:
        motion = select_motion(data, style)
        n = len(motion['global_root_positions'])
        if n < c.past_frames+c.future_frames:
            raise ValueError(f'Preview clip too short: {style}')
        size = min(c.style_max, n)
        start = max(0, (n-size)//3)
        target_start = min(n-c.past_frames-c.future_frames, start+size)
        references.append(motion_features(motion, parents, start=start, length=size).to(device))
        content = motion_features(motion, parents, start=target_start,
                                  length=c.past_frames+c.future_frames, anchor=c.past_frames-1).to(device)
        past.append(content[:c.past_frames]); future.append(content[c.past_frames:])
        sources.append(dict(style=style, filename=motion.get('filename'), reference_start=start,
                            reference_length=size, content_start=target_start,
                            heldout=style in data['holdout_styles']))
    latents = torch.cat([model.encode_style(r[None]) for r in references])
    metrics = {}
    if len(styles) > 1:
        cosines = latents @ latents.T
        metrics['probe/style_cosine_mean'] = float(cosines[~torch.eye(len(styles), dtype=torch.bool, device=device)].mean())
    past_batch, target = torch.stack(past), torch.stack(future)
    yaw = heading(layout.split(target)[1])
    trajectory = torch.cat((target[..., :2], yaw.sin()[..., None], yaw.cos()[..., None]), -1)
    for masked in (False, True):
        for t in (0, c.diffusion_steps-1):
            times = torch.full((len(styles),), t, dtype=torch.long, device=device)
            noisy = diffusion.q_sample(target/model.scale, times)
            predictions = {}
            for name, latent in [('matched', latents), ('swapped', latents.roll(1, 0))]:
                predictions[name] = model(noisy, times, past_batch, trajectory, latent=latent,
                                          mask_past=masked)*model.scale
            prefix = f'probe/t{t}/{"no_history" if masked else "history"}'
            for name, pred in predictions.items():
                metrics[f'{prefix}/{name}_mse'] = float((pred-target).square().mean())
            metrics[f'{prefix}/style_swap_rms'] = float((predictions['matched']-predictions['swapped']).square().mean().sqrt())
    common_motion = select_motion(data, 'Neutral' if 'Neutral' in data['styles'] else styles[0])
    common_start = min(len(common_motion['global_root_positions'])//2,
                       len(common_motion['global_root_positions'])-c.past_frames)
    common = motion_features(common_motion, parents, start=common_start,
                             length=c.past_frames, anchor=c.past_frames-1).to(device)
    positions = [[layout.split(r)[3].cpu().numpy() for r in references], [], []]
    titles = [[f'{s}: reference' + (' (held out)' if s in data['holdout_styles'] else '') for s in styles], [], []]
    commands = torch.tensor([.8, 0., 0.], device=device).repeat(max(1, round(seconds*c.fps)), 1)
    wrist = [i for i, name in enumerate(data['joint_names']) if 'wrist' in name.lower()]
    for i, style in enumerate(styles):
        for row, (name, history) in enumerate((('matched_history', past[i]), ('common_history', common)), 1):
            # Identical diffusion randomness across styles and histories.
            torch.manual_seed(seed)
            result = rollout(model, diffusion, history, references[i], commands)
            features = result['features']
            if not torch.isfinite(features).all():
                raise FloatingPointError('Non-finite preview rollout')
            pos = layout.split(features)[3]
            positions[row].append(pos.cpu().numpy())
            titles[row].append(f'{style}: {name.replace("_", " ")}')
            metrics[f'rollout/{style}/{name}/position_error_m'] = float((features[:, :2]-result['desired'][:, :2]).norm(dim=-1).mean())
            if len(wrist) == 2:
                metrics[f'rollout/{style}/{name}/wrist_separation_m'] = float((pos[:, wrist[0]]-pos[:, wrist[1]]).norm(dim=-1).mean())
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    prefix = directory/f'epoch_{epoch:04d}'
    np.savez_compressed(prefix.with_suffix('.npz'), **{
        f'{row}_{col}': poses for row, values in enumerate(positions) for col, poses in enumerate(values)})
    report = dict(epoch=epoch, seed=seed, commands=[.8, 0., 0.], seconds=seconds,
                  common_history_style=common_motion['style_name'], common_history_start=common_start,
                  sources=sources, metrics=metrics)
    prefix.with_suffix('.json').write_text(json.dumps(report, indent=2))
    render_comparison(positions, titles, parents, prefix.with_suffix('.gif'), c.fps,
                      f'Epoch {epoch} | kinematic preview | 0.8 m/s | fixed noise and references')
    return metrics, prefix.with_suffix('.gif')


def training_preview(model, diffusion, data, directory, epoch, styles=None, seconds=3., seed=2026):
    """Preserve model mode and training RNG streams, including on failure."""
    training = model.training
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        model.eval()
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            return _preview(model, diffusion, data, directory, epoch, styles, seconds, seed)
    finally:
        model.train(training)


def main():
    from ..train_diffusion import load_checkpoint
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--styles', nargs='+')
    parser.add_argument('--seconds', type=float, default=3.)
    args = parser.parse_args()
    model, diffusion, saved = load_checkpoint(args.checkpoint, args.device)
    with open(args.data, 'rb') as handle:
        data = pickle.load(handle)
    if saved['parents'] != data['parent_indices'] or saved['joint_names'] != data['joint_names']:
        raise ValueError('Checkpoint and data skeletons differ')
    metrics, video = training_preview(model, diffusion, data, args.output, saved['epoch']+1,
                                     args.styles, args.seconds)
    print(json.dumps(metrics, indent=2))
    print(video)


if __name__ == '__main__':
    main()
