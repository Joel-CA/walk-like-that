"""Compare the final joint checkpoint with the previously frozen preview inputs."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from walk_like_that.train_diffusion import load_checkpoint
from walk_like_that.data.dataset import MotionDataset
from walk_like_that.data.motion_repr import forward_kinematics
from walk_like_that.data.preprocess_amass import file_hash
from walk_like_that.demo import motion_features
from walk_like_that.evaluation.amass_development import evaluate_amass_development
from walk_like_that.evaluation.reproduction_validation import evaluate_development
from walk_like_that.evaluation.source_roundtrip import canonical_name
from walk_like_that.evaluation.style_blend_sweep import posture, save_csv
from walk_like_that.evaluation.training_preview import render_comparison
from walk_like_that.inference.rollout import rollout

PRIOR = Path('runs/joint_progress_20261103')
BASELINE = Path('runs/style_only_vs_joint_20261103')
GROUPS = {'seen': ['Aeroplane', 'Dinosaur', 'Zombie'],
          'unseen': ['Box', 'Jog', 'Gestures'], 'chicken': ['Chicken']}
LABELS = ['Reference', '100STYLE-only epoch100', 'Joint epoch34', 'Joint epoch100']


def generate(checkpoint, out, device):
    spec = json.loads((PRIOR/'manifest.json').read_text())
    campaign = json.loads(Path('runs/training_campaign/state.json').read_text())
    review = campaign['last_review']['result']
    checksum = file_hash(checkpoint)
    if review['decision'] != 'complete' or review['epoch'] != 100 or checksum != review['checkpoint_sha256']:
        raise ValueError('Final checkpoint does not match the completed campaign review')
    model, diffusion, saved = load_checkpoint(checkpoint, device)
    previous = torch.load(PRIOR/'checkpoints/epoch_0034.pt', map_location='cpu', weights_only=False)
    for key in ('config', 'parents', 'joint_names', 'joint_protocol', 'data_protocol_sha256', 'holdout_styles'):
        if saved[key] != previous[key]:
            raise ValueError('Checkpoint comparison differs: '+key)
    if not np.allclose(saved['offsets'], previous['offsets']) or saved['epoch'] != 99 or saved['step'] != 1875400:
        raise ValueError('Unexpected final skeleton/epoch/update count')
    if not all(torch.isfinite(v).all() for v in saved['model'].values() if torch.is_tensor(v)):
        raise ValueError('Nonfinite checkpoint')
    protocol = json.loads(Path('experiments/reproduction/diffusion_all100_local.json').read_text())
    dataset = MotionDataset('data/100style.pkl', model.config, manifest=protocol)
    lookup = {canonical_name(m['filename']): m for m in dataset.data['motions']}
    initial = motion_features(lookup[spec['initial_history']], saved['parents'],
                              length=model.config.past_frames, anchor=model.config.past_frames-1).to(device)
    inputs = {}
    rows = []
    with (BASELINE/'metrics.csv').open() as f:
        for row in csv.DictReader(f):
            if row['model'] in LABELS[:-1]:
                rows.append({k: v if k in ('model', 'reference', 'history') else float(v)
                             for k, v in row.items()})
    frames = round(spec['seconds']*model.config.fps)
    begin = round(spec['display_seconds'][0]*model.config.fps)
    with torch.inference_mode():
        for name in spec['references']:
            ref_path = PRIOR/f'reference_{name}.npz'
            shutil.copyfile(ref_path, out/ref_path.name)
            inputs[str(ref_path)] = file_hash(ref_path)
            with np.load(ref_path) as d:
                ref = torch.tensor(d['features'], device=device)
            for mode in ('common', 'matched'):
                for path in (BASELINE/f'{name}_{mode}_style100.npz', PRIOR/f'{name}_{mode}_epoch034.npz'):
                    shutil.copyfile(path, out/path.name)
                    inputs[str(path)] = file_hash(path)
                torch.manual_seed(spec['seed'])
                history = initial if mode == 'common' else ref[:model.config.past_frames]
                result = rollout(model, diffusion, history, ref,
                                 torch.tensor(spec['command'], device=device).repeat(frames, 1))
                result = {k: v.cpu() for k, v in result.items()}
                if not all(torch.isfinite(v).all() for v in result.values()):
                    raise ValueError('Nonfinite rollout: '+name)
                features = result['features']
                np.savez_compressed(out/f'{name}_{mode}_epoch100.npz',
                                    **{k: v.numpy() for k, v in result.items()},
                                    parents=saved['parents'], offsets=saved['offsets'], fps=model.config.fps)
                _, _, values = posture(features[begin:], model.layout, saved['joint_names'])
                root, rr, rot, world, _ = model.layout.split(features[begin:])
                fk, _ = forward_kinematics(torch.cat((rr[:, None], rot), 1), root,
                                           torch.as_tensor(saved['offsets']), saved['parents'])
                rows.append(dict(model=LABELS[-1], reference=name, history=mode,
                    condition_error_m=float((features[begin:, :2]-result['conditioned'][begin:, :2]).norm(dim=-1).mean()),
                    joystick_error_m=float((features[begin:, :2]-result['command_trajectory'][begin:, :2]).norm(dim=-1).mean()),
                    fk_rms_m=float((fk-world).square().mean().sqrt()),
                    **{k: float(v.mean()) for k, v in values.items()}))
                print(name, mode, 'finite', flush=True)
        sr = evaluate_development(model, diffusion, dataset.data, protocol)
        ar = evaluate_amass_development(model, diffusion, BASELINE/'cache',
                                       json.loads((BASELINE/'amass_protocol.json').read_text()))
    development = {}
    for label in ('style100', 'joint34'):
        path = BASELINE/f'{label}_development.json'
        inputs[str(path)] = file_hash(path)
        shutil.copyfile(path, out/path.name)
        development[label] = json.loads(path.read_text())
    development['joint100'] = dict(style=sr, amass=ar)
    (out/'joint100_development.json').write_text(json.dumps(development['joint100'], indent=2)+'\n')
    save_csv(out/'metrics.csv', rows)
    manifest = dict(status='generated', checkpoint=str(checkpoint), checkpoint_sha256=checksum,
                    epoch=100, updates=saved['step'], joint_protocol=saved['joint_protocol'],
                    spec=spec, input_sha256=inputs, seed=spec['seed'], command=spec['command'],
                    development={k: dict(style_mse=v['style']['macro_mse'], amass_mse=v['amass']['macro_mse'])
                                 for k, v in development.items()},
                    limits='Kinematic diagnostic examples; one rollout seed; no classifier or physics evaluation. '
                           'HumanEva references are novel clips, not guaranteed novel semantic styles. '
                           'Both final models have 100 epochs but joint has twice the updates and extra AMASS exposure.')
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    del model, diffusion


def render(out):
    from walk_like_that.data.motion_repr import MotionLayout
    manifest = json.loads((out/'manifest.json').read_text())
    with np.load(out/'reference_Chicken.npz') as d:
        parents = d['parents'].tolist()
    layout = MotionLayout(len(parents))
    for group, names in GROUPS.items():
        for mode in ('common', 'matched'):
            grid, titles = [], []
            for name in names:
                panels = []
                for filename, skip in [(f'reference_{name}.npz', 0), (f'{name}_{mode}_style100.npz', 120),
                                       (f'{name}_{mode}_epoch034.npz', 120), (f'{name}_{mode}_epoch100.npz', 120)]:
                    with np.load(out/filename) as d:
                        panels.append(layout.split(torch.from_numpy(d['features'][skip:]))[3].numpy())
                grid.append(panels)
                titles.append([name+': reference']+LABELS[1:])
            render_comparison(grid, titles, parents, out/f'{group}_{mode}.gif', 30,
                              '' if group == 'chicken' else f'{mode} history | generated seconds 4–8 | 0.8 m/s | fixed noise')
            print('Rendered', group, mode, flush=True)
    page = '''<!doctype html><meta charset="utf-8"><title>Final joint checkpoint: epoch 100</title>
<style>body{font:17px system-ui;max-width:1300px;margin:30px auto;padding:0 18px;background:#f5f6f8;color:#17212b}section{background:white;padding:20px;margin:24px 0;border-radius:12px}img{max-width:100%}td,th{padding:8px;text-align:right}summary{cursor:pointer}video{max-width:700px;width:100%}</style>
<h1>100STYLE + AMASS: final epoch-100 checkpoint</h1>
<p>Columns: <b>reference / 100STYLE-only epoch 100 / joint epoch 34 / joint epoch 100</b>.</p>
<p>Identical references, seed, 0.8 m/s forward command, and starting histories. GIFs show generated seconds 4–8 of each eight-second rollout; reference phases are not synchronized. These are kinematic motions, not a physics policy.</p>
<p>All 100 named 100STYLE classes were trained. HumanEva clips come from a collection absent from joint training; their semantic motions may resemble training data. Chicken is your previously inspected custom development example.</p>
<p><a href="metrics.csv">Posture and trajectory measurements</a> · <a href="manifest.json">Checkpoint/input provenance</a></p>
<section><h2>Identical fixed development probes</h2><table><tr><th>Model</th><th>100STYLE MSE</th><th>AMASS MSE</th></tr>'''
    for key, label in zip(('style100', 'joint34', 'joint100'), LABELS[1:]):
        r = manifest['development'][key]
        page += f'<tr><td>{label}</td><td>{r["style_mse"]:.6f}</td><td>{r["amass_mse"]:.6f}</td></tr>'
    page += '</table><p>Denoising MSE is not style accuracy. Both final models have 100 epochs, but joint training has twice the updates and additional AMASS exposure.</p></section>'
    for group, title in [('seen', 'Seen styles: Aeroplane, Dinosaur, Zombie'),
                         ('unseen', 'Unseen HumanEva references: Box, Jog, Gestures'), ('chicken', 'Your chicken walk')]:
        page += f'<section><h2>{title}</h2><h3>Common Neutral starting history</h3><img src="{group}_common.gif"><details><summary>Reference-matched starting history</summary><p>Starts from the reference posture; common history makes comparison of the reference influence easier.</p><img src="{group}_matched.gif"></details></section>'
    rows = list(csv.DictReader((out/'metrics.csv').open()))
    page += '<section><h2>Chicken posture, generated seconds 4–8</h2><table><tr><th>Model</th><th>Wrist spacing (m)</th><th>Forward lean (deg)</th><th>Knee flexion (deg)</th></tr>'
    for label in LABELS:
        row = next(r for r in rows if r['reference'] == 'Chicken' and r['model'] == label and r['history'] in ('common', 'reference'))
        page += '<tr><td>'+label+'</td>'+''.join(f'<td>{float(row[k]):.3f}</td>' for k in
                   ('wrist_separation_m', 'torso_forward_lean_deg', 'knee_flexion_deg'))+'</tr>'
    page += '</table><p>Reference statistics cover its four-second clip. These descriptive posture measurements are not phase-aligned reconstruction errors.</p></section>'
    page += '<section><h2>Original chicken video and extracted poses</h2><video controls src="../chicken_walk_20261030_v1/video_and_extracted_pose.mp4"></video></section>'
    (out/'index.html').write_text(page)
    manifest['status'] = 'complete'
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--render-only', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(2)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    if not args.render_only:
        generate(Path(args.checkpoint), out, args.device)
    render(out)
    print('Complete:', out/'index.html', flush=True)


if __name__ == '__main__':
    main()
