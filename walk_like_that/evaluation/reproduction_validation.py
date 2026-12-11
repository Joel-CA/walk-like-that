"""Fixed development-only denoising probes; final unseen styles are never scored."""
import torch
from .benchmark import evaluation_state
from .source_roundtrip import canonical_name
from ..demo import motion_features
from ..data.motion_repr import heading
from ..data.reproduction_protocol import json_hash


def evaluate_development(model, diffusion, data, manifest):
    lookup = {canonical_name(m['filename']):m for m in data['development_motions']}
    c = model.config
    device = next(model.parameters()).device
    rows = []
    with evaluation_state(model):
        for row in manifest['splits']['development']:
            if row['style'] in manifest['holdout_styles']:
                raise ValueError('Unseen-style leakage in development evaluation')
            motion = lookup[row['filename']]
            # First five seconds as reference, immediately following 30 frames as content.
            # For short clips, use two disjoint windows with the minimum reference length.
            n = len(motion['global_root_positions']); length = c.past_frames+c.future_frames
            size = min(c.style_max,n-length)
            if size < c.style_min:
                raise ValueError('Development clip too short for disjoint reference/content')
            ref = motion_features(motion,data['parent_indices'],0,size).to(device)[None]
            content = motion_features(motion,data['parent_indices'],size,length,anchor=c.past_frames-1).to(device)
            past, target = content[:c.past_frames][None],content[c.past_frames:][None]
            yaw = heading(model.layout.split(target)[1])
            trajectory = torch.cat((target[...,:2],yaw.sin()[...,None],yaw.cos()[...,None]),-1)
            values=[]
            for seed in (101,202):
                for t in (0,c.diffusion_steps-1):
                    torch.manual_seed(seed)
                    times=torch.tensor([t],device=device)
                    noisy=diffusion.q_sample(target/model.scale,times)
                    pred=model(noisy,times,past,trajectory,ref,mask_past=False)*model.scale
                    mse=float((pred-target).square().mean())
                    if not torch.isfinite(pred).all():raise FloatingPointError('Nonfinite development prediction')
                    values.append(dict(seed=seed,timestep=t,mse=mse))
            rows.append(dict(style=row['style'],filename=row['filename'],reference_start=0,
                reference_length=size,content_start=size,probes=values,mse=sum(v['mse'] for v in values)/len(values)))
    if not rows:raise ValueError('No development clips')
    return dict(version=1,data_protocol_sha256=json_hash(manifest),
        purpose='known-style development diagnostics; fixed final epoch selection',
        macro_mse=sum(r['mse'] for r in rows)/len(rows),per_style=rows)
