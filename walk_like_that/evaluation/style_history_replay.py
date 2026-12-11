"""Paired local-frame history interventions without changing production rollout."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from ..demo import motion_features
from ..train_diffusion import load_checkpoint
from ..data.motion_repr import heading, transform_motion
from ..inference.rollout import rollout, blend
from ..inference.style_interpolation import slerp
from .style_blend_sweep import select_clip, posture, save_csv
from .style_decoder_probe import input_digest
from .training_preview import render_comparison

TRIPLETS = ((.55, .6, .65), (.6, .65, .7), (.75, .8, .85))
WEIGHTS = tuple(sorted({w for group in TRIPLETS for w in group}))
SEEDS = (2026, 2027, 2028)


class RecordingDiffusion:
    """Transparent CPU sampler wrapper; copying state consumes no randomness."""
    def __init__(self, diffusion):
        self.diffusion, self.calls = diffusion, []

    def sample(self, model, past, trajectory, latent, style_weight=2., past_weight=-1.):
        if past.device.type != 'cpu':
            raise ValueError('This paired replay records CPU RNG only')
        record = dict(history=past.clone(), trajectory=trajectory.clone(), latent=latent.clone(),
                      rng_before=torch.get_rng_state().clone(),
                      style_weight=style_weight, past_weight=past_weight)
        original = input_digest(past, trajectory, latent)
        prediction = self.diffusion.sample(model, past, trajectory, latent, style_weight, past_weight)
        if input_digest(past, trajectory, latent) != original:
            raise ValueError('Sampler mutated conditioning inputs')
        record.update(prediction=prediction.clone(), rng_after=torch.get_rng_state().clone())
        self.calls.append(record)
        return prediction


def replay(model, diffusion, record, history, latent):
    """Reuse every diffusion draw, preserving the caller's RNG and input tensors."""
    original = input_digest(history, record['trajectory'], latent)
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(record['rng_before'])
        result = diffusion.sample(model, history, record['trajectory'], latent,
                                  record['style_weight'], record['past_weight'])
        if not torch.equal(torch.get_rng_state(), record['rng_after']):
            raise ValueError('Paired replay consumed a different RNG stream')
    if input_digest(history, record['trajectory'], latent) != original:
        raise ValueError('Replay mutated conditioning inputs')
    return result


def verify_trace(model, result, calls):
    """Reconstruct world conversion, overlap and committed frames from raw samples."""
    layout, c = model.layout, model.config
    pending = calls[0]['prediction'][0, :0]
    checks, stages = [], []
    starts = result['condition_call_start'].tolist()
    for i, (start, record) in enumerate(zip(starts, calls)):
        anchor = result['condition_anchor'][i]
        origin = torch.cat((anchor[:2], anchor.new_zeros(1)))
        raw = record['prediction'][0]
        world = transform_motion(raw, layout, origin, anchor[2])
        back = transform_motion(world, layout, origin, anchor[2], inverse=True)
        canonical = transform_motion(raw, layout, torch.zeros(3), torch.tensor(0.))
        roundtrip = float((back-canonical).abs().max())
        blended = blend(pending, world, layout)
        end = starts[i+1] if i+1 < len(starts) else len(result['features'])
        stride = end-start
        committed_error = float((blended[:stride]-result['features'][start:end]).abs().max())
        outside_overlap = float((blended[len(pending):]-world[len(pending):]).abs().max())
        anchor_error = max(float(record['history'][0, -1, :2].abs().max()),
                           abs(float(heading(layout.split(record['history'][0, -1])[1]))))
        trajectory_error = float((record['trajectory'][0]-result['condition_local'][i]).abs().max())
        if max(roundtrip, committed_error, outside_overlap, anchor_error, trajectory_error) > 1e-4:
            raise ValueError('Coordinate/overlap/conditioning reconstruction failed')
        checks.append(dict(call=i, start=start, roundtrip_error=roundtrip,
                           committed_error=committed_error, outside_overlap_error=outside_overlap,
                           anchor_error=anchor_error, trajectory_error=trajectory_error))
        stages.append(dict(raw=raw, world=world, blended=blended, committed=blended[:stride]))
        pending = blended[stride:stride+c.overlap]
    return checks, stages


def metric(features, layout, names):
    if not torch.isfinite(features).all():
        raise ValueError('Nonfinite history replay result')
    return {k: float(v.mean()) for k, v in posture(features, layout, names)[2].items()}


def save_trace(path, calls, result):
    values = {key: torch.stack([r[key] for r in calls]).numpy()
              for key in ('history', 'trajectory', 'latent', 'rng_before', 'rng_after', 'prediction')}
    np.savez_compressed(path, **values,
                        **{key: value.numpy() for key, value in result.items()})


def run(checkpoint, data_path, output):
    torch.set_num_threads(2)
    out = Path(output); out.mkdir(parents=True, exist_ok=False)
    model, diffusion, saved = load_checkpoint(checkpoint, 'cpu'); model.eval()
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    assert saved['joint_names'] == data['joint_names'] and saved['parents'] == data['parent_indices']
    c, layout, names = model.config, model.layout, saved['joint_names']
    neutral = select_clip(data, 'Neutral', 'FW')
    start = len(neutral['global_root_positions'])//2
    seed_motion = motion_features(neutral, saved['parents'], start=start, length=c.past_frames,
                                  anchor=c.past_frames-1)
    commands = torch.tensor([.8, 0., 0.]).repeat(4*c.fps, 1)
    manifest = dict(status='running', checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    epoch=saved['epoch']+1, weights=WEIGHTS, triplets=TRIPLETS, seeds=SEEDS,
                    seconds=4, attention=[2., -1.], command=[.8, 0., 0.],
                    history=dict(filename=neutral['filename'], start=start),
                    grid_selection='Adaptive diagnostic grid: 60%/65% centers bracket the joint decoder probe switching region; '
                    '80% retained for the user-reported region. Not a held-out evaluation.',
                    intervention='For each central 60%/65%/80% rollout call, hold its trajectory and full RNG stream fixed. '
                    'Cross all three nearby latents with five histories: each nearby generated history, '
                    'fixed initial Neutral history, and advancing recorded Neutral history. '
                    'All donor histories are anchored at their final root xy/yaw in the call-local frame.',
                    limits='One style pair, three reference pairs/seeds, one command. Replayed histories are interventions, '
                    'not deployable rollout policies. No linear-perception or memorization inference.')
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    rows, stage_rows, checks, paired_checks = [], [], [], []
    with torch.inference_mode():
        for case in ('FW', 'SW', 'TR1'):
            folder = out/case; folder.mkdir()
            refs = []
            for style in ('Aeroplane', 'Dinosaur'):
                motion = select_clip(data, style, case)
                ref_start = (len(motion['global_root_positions'])-c.style_max)//2
                refs.append(motion_features(motion, saved['parents'], start=ref_start, length=c.style_max))
            a, b = [model.encode_style(r[None]) for r in refs]
            latents = {w: slerp(a, b, w) for w in WEIGHTS}
            if not all(torch.allclose(z.norm(dim=-1), torch.ones(1), atol=1e-6) for z in latents.values()):
                raise ValueError('Nonunit style latent')
            animations = {}
            for seed in SEEDS:
                traces = {}
                for correction in (True, False):
                    for weight in WEIGHTS:
                        torch.manual_seed(seed)
                        recorder = RecordingDiffusion(diffusion)
                        result = rollout(model, recorder, seed_motion, refs[0], commands,
                                         correction=correction, latent_schedule=lambda _: latents[weight])
                        validation, stages = verify_trace(model, result, recorder.calls)
                        traces[(correction, weight)] = recorder.calls
                        for row in validation:
                            checks.append(dict(case=case, seed=seed, correction=correction, weight=weight, **row))
                        for i, stage in enumerate(stages):
                            for kind, features in stage.items():
                                stage_rows.append(dict(case=case, seed=seed, correction=correction, weight=weight,
                                    call=i, start=int(result['condition_call_start'][i]), stage=kind,
                                    **metric(features, layout, names)))
                        save_trace(folder/f'seed{seed}_B{weight:.2f}_correction{int(correction)}.npz', recorder.calls, result)
                        if seed == SEEDS[0]:
                            animations[(correction, weight)] = layout.split(result['features'])[3].numpy()
                for triplet in TRIPLETS:
                    center = triplet[1]; central = traces[(True, center)]
                    assert torch.equal(central[0]['prediction'], traces[(False, center)][0]['prediction'])
                    for i, record in enumerate(central):
                        frame = i*(c.future_frames-c.overlap)
                        if frame+c.future_frames-c.overlap > len(commands):
                            continue  # Exclude the truncated final commit from causal summaries.
                        histories = {f'generated_B{w:.2f}': traces[(True, w)][i]['history'] for w in triplet}
                        histories['fixed_neutral'] = central[0]['history']
                        recorded = motion_features(neutral, saved['parents'], start=start+frame,
                                                  length=c.past_frames, anchor=c.past_frames-1)
                        histories['recorded_neutral'] = recorded[None]
                        paired = []
                        for tag, history in histories.items():
                            if history[0, -1, :2].abs().max() > 1e-5 or abs(float(heading(layout.split(history[0, -1])[1]))) > 1e-5:
                                raise ValueError('Donor history is not in the shared local frame')
                            for weight in triplet:
                                prediction = replay(model, diffusion, record, history, latents[weight])
                                residual = None
                                if tag == f'generated_B{center:.2f}' and weight == center:
                                    residual = float((prediction-record['prediction']).abs().max())
                                    if residual > 1e-6:
                                        raise ValueError('Actual-history replay does not reproduce captured sample')
                                    paired_checks.append(dict(case=case, seed=seed, center=center, call=i,
                                                             exact_replay_max_error=residual))
                                rows.append(dict(case=case, seed=seed, center=center, call=i, start=frame,
                                                 history=tag, weight=weight,
                                                 input_sha256=input_digest(history, record['trajectory'], latents[weight], record['rng_before']),
                                                 **metric(prediction[0], layout, names)))
                                paired.append(prediction[0].numpy())
                        np.savez_compressed(folder/f'seed{seed}_center{center:.2f}_call{i:02d}_paired.npz',
                            features=np.array(paired), histories=torch.cat(list(histories.values())).numpy(),
                            history_names=np.array(list(histories)), weights=np.array(triplet),
                            trajectory=record['trajectory'].numpy(), rng_before=record['rng_before'].numpy(),
                            rng_after=record['rng_after'].numpy(), latents=torch.cat([latents[w] for w in triplet]).numpy())
                save_csv(out/'replay_metrics.csv', rows)
                save_csv(out/'rollout_stage_metrics.csv', stage_rows)
                save_csv(out/'coordinate_overlap_checks.csv', checks)
                save_csv(out/'paired_replay_checks.csv', paired_checks)
                print(case, seed, 'traced rollouts and paired histories complete', flush=True)
            for group in TRIPLETS:
                render_comparison([[animations[(correction, w)] for w in group] for correction in (True, False)],
                    [[f'{"Correction on" if correction else "Correction off"}: {w:.0%} Dinosaur' for w in group]
                     for correction in (True, False)], saved['parents'], folder/f'correction_{group[1]:.2f}.gif',
                     c.fps, f'{case}: seed {SEEDS[0]} | same Neutral start and noise')
    manifest.update(status='complete', paired_predictions=len(rows), rollout_calls=len(checks),
                    exact_replays=len(paired_checks), traced_rollouts=3*len(SEEDS)*len(WEIGHTS)*2)
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print('Complete:', out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'data', 'output'):
        p.add_argument('--'+name, required=True)
    a = p.parse_args(); run(a.checkpoint, a.data, a.output)


if __name__ == '__main__':
    main()
