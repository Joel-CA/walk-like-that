"""Offline RL references: piecewise random commands and cached style changes."""
import argparse
import pickle
from pathlib import Path
import numpy as np
import torch
from ..train_diffusion import load_checkpoint
from ..demo import motion_features, save_rollout
from .rollout import rollout


def generate_dataset(checkpoint, data, output, clips=10, seconds=600., device='cpu', seed=42, transitions=False):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model, diffusion, saved = load_checkpoint(checkpoint, device)
    c = model.config
    with open(data, 'rb') as handle:
        dataset = pickle.load(handle)
    if dataset['parent_indices'] != saved['parents'] or dataset['joint_names'] != saved['joint_names']:
        raise ValueError('Dataset and checkpoint skeletons differ')
    motions = [m for m in dataset['train_motions'] if len(m['global_root_positions']) >= c.style_min]
    if not motions:
        raise ValueError('No eligible style references')
    total = round(seconds*c.fps)
    for clip in range(clips):
        source = motions[clip % len(motions)]
        commands = torch.zeros(total, 3, device=device)
        index = 0
        while index < total:
            duration = int(rng.uniform(1.5, 4.5)*c.fps)
            commands[index:index+duration] = torch.tensor([rng.uniform(-.5, 1.5), rng.uniform(-.5, .5), rng.uniform(-1., 1.)], device=device)
            index += duration
        latents = []
        with torch.no_grad():
            for _ in range(int(np.ceil(seconds/5))):
                reference = motions[rng.integers(len(motions))] if transitions else source
                size = int(rng.integers(c.style_min, min(c.style_max, len(reference['global_root_positions']))+1))
                start = int(rng.integers(len(reference['global_root_positions'])-size+1))
                features = motion_features(reference, saved['parents'], start, size).to(device)
                latents.append(model.encode_style(features[None]))
        reference = motion_features(source, saved['parents'], length=c.style_min).to(device)
        seed_motion = motion_features(source, saved['parents'], length=c.past_frames, anchor=c.past_frames-1).to(device)
        result = rollout(model, diffusion, seed_motion, reference, commands,
                         latent_schedule=lambda frame: latents[min(frame//(5*c.fps), len(latents)-1)])
        save_rollout(Path(output)/f'{clip:05d}.npz', result, saved,
                     '__transitions__' if transitions else source['style_name'], source['offsets'])
        print(f'Saved reference {clip+1}/{clips}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--clips', type=int, default=10)
    parser.add_argument('--seconds', type=float, default=600.)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--transitions', action='store_true')
    generate_dataset(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
