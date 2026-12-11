"""Paired reference/content and single-block/autoregressive diagnostics."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .benchmark import evaluation_state, macro_mean
from .inference_sweep import arguments, load_inputs
from .kinematic_metrics import pose_breakdown_metrics, rollout_metrics
from .training_preview import render_comparison
from ..data.motion_repr import heading, yaw_matrix
from ..demo import motion_features
from ..inference.rollout import rollout, command_trajectory
from ..utils.experiment import ExperimentLogger


def native_commands(content, layout, past_frames, fps):
    """Invert command_trajectory's discrete integration, including heading changes."""
    root, rotation, _, _, _ = layout.split(content)
    yaw = heading(rotation)
    previous = slice(past_frames-1, -1)
    current = slice(past_frames, None)
    velocity = (yaw_matrix(yaw[previous]).transpose(-1, -2)[:, :2, :2]
                @ ((root[current, :2]-root[previous, :2])*fps)[..., None]).squeeze(-1)
    angle = yaw[current]-yaw[previous]
    return torch.cat((velocity, (torch.atan2(angle.sin(), angle.cos())*fps)[:, None]), -1)


def disjoint_start(n, length, content_start, content_length, preferred=0):
    choices = np.arange(n-length+1)
    choices = choices[(choices+length <= content_start) | (choices >= content_start+content_length)]
    if not len(choices):
        raise ValueError('No disjoint style reference for diagnostic content')
    return int(choices[np.argmin(abs(choices-preferred))])


def make_cases(data, config, manifest):
    """Explicit, nested reference windows; cross-clip controls never reuse a clip."""
    motions = {m['filename']:m for m in data['motions']}
    length = round(manifest['seconds']*config.fps)
    lengths = sorted({config.style_min, (config.style_min+config.style_max)//2, config.style_max})
    cases = []
    for ri, row in enumerate(manifest['rollouts']):
        motion = motions[row['filename']]
        n = len(motion['global_root_positions'])
        start = min(row['history_start'], n-config.past_frames-length)
        if start < 0:
            raise ValueError('Diagnostic clip is too short for the full horizon')
        ref_start = disjoint_start(n, max(lengths), start, config.past_frames+length, row['reference_start'])
        others = sorted((m for m in data['motions'] if m['style_name']==row['style']
                         and m['filename']!=row['filename']
                         and len(m['global_root_positions'])>=max(lengths)), key=lambda m:m['filename'])
        split_styles = manifest['holdout_styles'] if row['split']=='heldout' else manifest['seen_styles']
        wrong = sorted((m for m in data['motions'] if m['style_name'] in split_styles
                        and m['style_name']!=row['style'] and len(m['global_root_positions'])>=max(lengths)),
                       key=lambda m:m['filename'])
        if not others or not wrong:
            raise ValueError('Reference diagnostic needs cross-clip and wrong-style controls')
        # Rotate choices across the two target windows to include multiple actions.
        sources = [('same_clip', motion, ref_start), ('cross_clip', others[ri%len(others)], 0),
                   ('wrong_style', wrong[ri%len(wrong)], 0)]
        # Optional named action controls supplement the original paired cases.
        for action in manifest.get('diagnostic_reference_actions', []):
            choices = [m for m in others if Path(m['filename']).stem.rsplit('_',1)[-1] == action]
            if not choices:
                raise ValueError(f'Missing cross-clip {action} reference for {row["style"]}')
            source = choices[ri%len(choices)]
            sources.append((f'cross_clip_{action}', source, (len(source['global_root_positions'])-max(lengths))//2))
        for size in lengths:
            for condition, source, ref in sources:
                if condition.startswith('cross_clip_') and size != max(lengths):
                    continue
                cases.append(dict(id=len(cases), reference_index=ri, filename=row['filename'],
                                  style=row['style'], split=row['split'], content_start=start,
                                  reference_filename=source['filename'], reference_style=source['style_name'],
                                  reference_action=Path(source['filename']).stem.rsplit('_',1)[-1],
                                  reference_start=ref, reference_length=size, condition=condition,
                                  # Fixed full-length target-style reference for ALL comparisons.
                                  anchor_reference_start=ref_start, anchor_reference_length=max(lengths)))
    return cases


def embedding_audit(model, data, output, clips_per_style=4):
    """Clip-disjoint nearest-neighbor diagnostics; never a trained classifier score."""
    device = next(model.parameters()).device
    config = model.config
    rows, features = [], []
    lengths = sorted({config.style_min, (config.style_min+config.style_max)//2, config.style_max})
    grouped = {s:sorted([m for m in data['motions'] if m['style_name']==s and
                       len(m['global_root_positions'])>=max(lengths)], key=lambda m:m['filename']) for s in data['styles']}
    count = min(clips_per_style, min(len(v) for v in grouped.values()))
    if count < 2:
        raise ValueError('Embedding audit requires at least two usable clips per style')
    for style, choices in grouped.items():
        for i in np.linspace(0, len(choices)-1, count, dtype=int):
            motion = choices[i]
            start = (len(motion['global_root_positions'])-max(lengths))//2
            for length in lengths:
                root = motion['global_root_positions'][start:start+length]
                rows.append(dict(style=style, filename=motion['filename'],
                                 action=Path(motion['filename']).stem.rsplit('_',1)[-1],
                                 length=length, start=start, split='heldout' if style in data['holdout_styles'] else 'seen',
                                 speed_mps=float(np.linalg.norm(np.diff(root[:,:2],axis=0),axis=1).mean()*config.fps)))
                features.append(motion_features(motion,data['parent_indices'],start=start,length=length))
    embeddings = []
    for start in range(0,len(features),32):
        batch = features[start:start+32]
        padded = pad_sequence(batch,batch_first=True).to(device)
        mask = torch.arange(padded.shape[1],device=device)[None] >= torch.tensor([len(x) for x in batch],device=device)[:,None]
        embeddings.append(model.encode_style(padded,mask).cpu())
    z = torch.cat(embeddings).numpy(); similarities = z@z.T
    records = []
    for i, row in enumerate(rows):
        for group in ('all_actions','same_action','different_action'):
            eligible = [j for j,r in enumerate(rows) if r['filename']!=row['filename'] and r['length']==row['length']
                        and (group=='all_actions' or (r['action']==row['action'])==(group=='same_action'))]
            if not eligible: continue
            nearest = max(eligible,key=lambda j:similarities[i,j])
            records.append({**row,'action_filter':group,'neighbor_style':rows[nearest]['style'],
                            'neighbor_filename':rows[nearest]['filename'],'same_style':float(rows[nearest]['style']==row['style']),
                            'positive_candidates':sum(rows[j]['style']==row['style'] for j in eligible),
                            'cosine':float(similarities[i,nearest]),'speed_difference_mps':abs(row['speed_mps']-rows[nearest]['speed_mps'])})
    summary = {}
    for split in ('heldout','seen'):
        for group in ('all_actions','same_action','different_action'):
            for length in lengths:
                subset = [r for r in records if r['split']==split and r['action_filter']==group and r['length']==length]
                if subset:
                    supported = [r for r in subset if r['positive_candidates'] > 0]
                    prefix = f'embedding/{split}/{group}/length_{length}'
                    summary[prefix+'/queries_with_positive_candidate'] = len(supported)
                    summary[prefix+'/queries'] = len(subset)
                    if supported:
                        summary[prefix+'/neighbor_same_style'] = macro_mean(supported,'same_style')
    np.savez_compressed(output/'embeddings.npz',embeddings=z)
    (output/'embeddings.json').write_text(json.dumps(dict(rows=rows,neighbors=records,metrics=summary,
                    clips_per_style=count,caveat='Clip-disjoint retrieval diagnostic; labels only used for analysis.'),indent=2,allow_nan=False))
    return summary


def summarize_rows(rows):
    groups = defaultdict(list)
    for r in rows:
        key = '/'.join((r['split'],r['stage'],r['condition'],str(r['reference_length']),r['history'],r['command']))
        groups[key].append(r)
    metrics = {}
    for group, subset in groups.items():
        for key in subset[0]['measurements']:
            metrics[f'diagnostic/{group}/{key}'] = macro_mean(subset,key)
    return metrics


def evaluate_references(model, diffusion, data, manifest, output, video=True, logger=None):
    output = Path(output); output.mkdir(parents=True,exist_ok=True)
    config, layout = model.config, model.layout
    device = next(model.parameters()).device
    cases = make_cases(data,config,manifest)
    motions = {m['filename']:m for m in data['motions']}
    horizon = round(manifest['seconds']*config.fps)
    common_spec = manifest['common_history']
    common = motion_features(motions[common_spec['filename']],data['parent_indices'],start=common_spec['start'],
                             length=config.past_frames,anchor=config.past_frames-1).to(device)
    pictures = {}; records = []
    (output/'cases.json').write_text(json.dumps(dict(cases=cases,manifest=manifest),indent=2))
    with evaluation_state(model):
        for case in cases:
            motion = motions[case['filename']]
            content = motion_features(motion,data['parent_indices'],start=case['content_start'],
                                      length=config.past_frames+horizon,anchor=config.past_frames-1).to(device)
            target = content[config.past_frames:]
            reference = motion_features(motions[case['reference_filename']],data['parent_indices'],
                                        start=case['reference_start'],length=case['reference_length']).to(device)
            anchor = motion_features(motion,data['parent_indices'],start=case['anchor_reference_start'],
                                     length=case['anchor_reference_length']).to(device)
            latent = model.encode_style(reference[None])
            requested_commands = manifest.get('diagnostic_commands', ['native', 'straight'])
            command_sets = {name: (native_commands(content,layout,config.past_frames,config.fps)
                            if name=='native' else torch.tensor(manifest['commands'][name],device=device).repeat(horizon,1))
                            for name in requested_commands}
            offsets = torch.as_tensor(motion['offsets'],device=device)
            for seed in manifest['seeds']:
                torch.manual_seed(seed)
                noise = torch.randn(1,config.future_frames,layout.dim,device=device)
                for history_name, history in (('matched',content[:config.past_frames]),('common',common)):
                    for command_name, commands in command_sets.items():
                        expected = command_trajectory(commands,config.fps)
                        trajectory = expected[:config.future_frames][None]
                        times = torch.tensor([config.diffusion_steps-1],device=device)
                        noisy = diffusion.q_sample(target[:config.future_frames][None]/model.scale,times,noise)
                        high_noise = model(noisy,times,history[None],trajectory,latent=latent)[0]*model.scale
                        torch.manual_seed(seed)
                        block = diffusion.sample(model,history[None],trajectory,latent)[0]
                        torch.manual_seed(seed)
                        generated = rollout(model,diffusion,history,reference,commands)['features']
                        for stage, features in (('high_noise',high_noise),('single_block',block),('rollout',generated)):
                            measurements = rollout_metrics(features,anchor,expected[:len(features)],layout,offsets,
                                                           data['parent_indices'],data['joint_names'],config.fps)
                            measurements.update(pose_breakdown_metrics(features,anchor,layout,data['joint_names']))
                            # Fixed-speed generation has no phase-aligned ground-truth target.
                            if command_name=='native':
                                measurements['native_target_feature_mse'] = float((features-target[:len(features)]).square().mean())
                            records.append({**case,'seed':seed,'history':history_name,'command':command_name,
                                            'stage':stage,**measurements,'measurements':list(measurements)})
                        label=f'case{case["id"]}_{command_name}_{history_name}_seed{seed}'
                        np.savez_compressed(output/f'{label}.npz',positions=layout.split(generated)[3].cpu().numpy(),
                                            single_block=layout.split(block)[3].cpu().numpy(),
                                            high_noise=layout.split(high_noise)[3].cpu().numpy(),expected=expected.cpu().numpy())
                        if (case['reference_index']%2==0 and case['reference_length']==config.style_max
                                and seed==manifest['seeds'][0] and history_name=='common' and command_name=='straight'):
                            ref = layout.split(anchor)[3].cpu().numpy()
                            pictures[(case['reference_index'],'reference')] = np.tile(ref,(int(np.ceil(horizon/len(ref))),1,1))[:horizon]
                            pictures[(case['reference_index'],case['condition'])] = layout.split(generated)[3].cpu().numpy()
            # Save incremental records so a time-limited diagnostic is visibly incomplete.
            (output/'progress.json').write_text(json.dumps(dict(completed_cases=case['id']+1,total_cases=len(cases))))
            if logger:
                subset = records[-len(manifest['seeds'])*2*len(command_sets)*3:]
                logger.log({'progress/cases':case['id']+1,'progress/total_cases':len(cases),
                            **summarize_rows(subset)},case['id'])
            print(f'Reference case {case["id"]+1}/{len(cases)} complete',flush=True)
        embedding_metrics = embedding_audit(model,data,output)
    metrics = {**summarize_rows(records),**embedding_metrics}
    report = dict(manifest=manifest,cases=len(cases),rollout_count=len(cases)*len(manifest['seeds'])*2*len(command_sets),
                  records=records,metrics=metrics,stage_biases={'high_noise':[0.,0.],'single_block':[2.,-1.],'rollout':[2.,-1.]},
                  torch_version=torch.__version__,device=str(device),
                  gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None)
    if not all(np.isfinite(v) for v in metrics.values()):
        raise FloatingPointError('Nonfinite reference diagnostic summary')
    if video:
        indices = list(range(0,len(manifest['rollouts']),2))
        conditions = ('reference','same_clip','cross_clip','wrong_style',
                      *(f'cross_clip_{a}' for a in manifest.get('diagnostic_reference_actions', [])))
        render_comparison([[pictures[(i,condition)] for i in indices] for condition in conditions],
                          [[f'{manifest["rollouts"][i]["style"]}: {condition}' for i in indices] for condition in conditions],
                          data['parent_indices'],output/'references.gif',config.fps,
                          'Fixed target-style reference | common history | seed 101 | 0.8 m/s')
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    return report


def main():
    args, options = arguments(__doc__)
    model,diffusion,data,manifest,provenance = load_inputs(args)
    output = Path(args['output']); output.mkdir(parents=True,exist_ok=True)
    with ExperimentLogger(options,output,'reference-diagnostics',provenance) as logger:
        report = evaluate_references(model,diffusion,data,manifest,output,logger=logger)
        report.update(provenance=provenance,wandb=logger.metadata)
        (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        logger.log(report['metrics'],report['cases'])
        logger.video('preview/reference_conditions',output/'references.gif',report['cases'])


if __name__ == '__main__':
    main()
