"""Generate an offline motion reference preview generated kinematic motion."""
import argparse
import pickle
from pathlib import Path
import numpy as np
import torch
from .train_diffusion import load_checkpoint
from .data.motion_repr import encode_motion
from .utils.rotation import quat_to_rotmat
from .inference.rollout import rollout


def motion_features(motion, parents, start=0, length=None, anchor=0):
    end = None if length is None else start+length
    local = quat_to_rotmat(torch.from_numpy(motion['local_joint_rotations'][start:end]))
    root = torch.from_numpy(motion['global_root_positions'][start:end])
    return encode_motion(local, root, torch.from_numpy(motion['offsets']), parents, anchor)


def save_rollout(path, result, metadata, style_name, offsets=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    values = {k: v.detach().cpu().numpy() for k, v in result.items()}
    np.savez_compressed(path, **values, parents=metadata['parents'],
                        joint_names=np.array(metadata['joint_names']),
                        offsets=metadata['offsets'] if offsets is None else offsets,
                        fps=metadata['config']['fps'], style_name=style_name)


def generate(checkpoint, data, output, seconds=10., style_index=0, command=(1., 0., 0.), device='cpu', seed=42, external_reference=None):
    torch.manual_seed(seed)
    model, diffusion, saved = load_checkpoint(checkpoint, device)
    with open(data, 'rb') as handle:
        dataset = pickle.load(handle)
    if dataset['parent_indices'] != saved['parents'] or dataset['joint_names'] != saved['joint_names']:
        raise ValueError('Dataset and checkpoint skeletons differ')
    if external_reference:
        from .data.external_reference import load_reference
        reference = load_reference(external_reference, saved).to(device)
        motion = next(m for m in dataset['motions'] if m['style_name'] == 'Neutral')
    else:
        motion = dataset['motions'][style_index]
    p = model.config.past_frames
    seed_motion = motion_features(motion, saved['parents'], length=p, anchor=p-1).to(device)
    if not external_reference:
        reference = motion_features(motion, saved['parents'], length=model.config.style_max).to(device)
    commands = torch.tensor(command, device=device).repeat(round(seconds*model.config.fps), 1)
    result = rollout(model, diffusion, seed_motion, reference, commands)
    save_rollout(output, result, saved, Path(external_reference).stem if external_reference else motion['style_name'], saved['offsets'] if external_reference else motion['offsets'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', default='runs/generated/motion.npz')
    parser.add_argument('--seconds', type=float, default=10.)
    parser.add_argument('--style-index', type=int, default=0)
    parser.add_argument('--command', nargs=3, type=float, default=[1., 0., 0.])
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--external-reference', help='Imported external style NPZ; initializes history from Neutral')
    parser.add_argument('--preview', action='store_true')
    args = vars(parser.parse_args())
    preview = args.pop('preview')
    generate(**args)
    if preview:
        from .utils.visualization import preview_motion
        preview_motion(args['output'])


if __name__ == '__main__':
    main()
