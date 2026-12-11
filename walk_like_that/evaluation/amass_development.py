"""Deterministic denoising probes from frozen, disjoint AMASS source-folder holdouts."""
import json
from pathlib import Path
import numpy as np
import torch
from .benchmark import evaluation_state
from ..data.amass_protocol import validate_protocol
from ..data.preprocess_amass import file_hash, identity
from ..data.motion_repr import encode_motion, heading
from ..utils.rotation import quat_to_rotmat


def evaluate_amass_development(model,diffusion,cache_path,protocol):
    path=Path(cache_path);path=path/'manifest.json' if path.is_dir() else path
    manifest=json.loads(path.read_text());validate_protocol(protocol,manifest,file_hash(path))
    entries={e['path']:e for e in manifest['entries']};c=model.config
    device=next(model.parameters()).device;rows=[];subsets={}
    with evaluation_state(model):
        for subset,names in protocol['development_probes'].items():
            values=[]
            for name in names:
                entry=entries[name];fp=(path.parent/name).resolve()
                if not fp.is_relative_to(path.parent.resolve()) or file_hash(fp)!=entry['sha256']:
                    raise ValueError('Development cache path/hash mismatch')
                with np.load(fp,allow_pickle=False) as d:
                    if float(d['fps'])!=c.fps:raise ValueError('Development FPS mismatch')
                    q=torch.from_numpy(d['local_quaternions']).float()
                    root=torch.from_numpy(d['global_root_positions']).float()
                    offsets=torch.from_numpy(d['offsets']).float();parents=d['parents'].tolist()
                length=c.past_frames+c.future_frames;size=min(c.style_max,len(root)-length)
                if size<c.style_min:raise ValueError('Development clip too short for disjoint reference/content')
                ref=encode_motion(quat_to_rotmat(q[:size]),root[:size],offsets,parents,0)[None].to(device)
                content=encode_motion(quat_to_rotmat(q[size:size+length]),root[size:size+length],offsets,parents,c.past_frames-1).to(device)
                past=content[:c.past_frames][None];target=content[c.past_frames:][None]
                yaw=heading(model.layout.split(target)[1]);trajectory=torch.cat((target[...,:2],yaw.sin()[...,None],yaw.cos()[...,None]),-1)
                probes=[]
                for seed in protocol['evaluation']['seeds']:
                    for t in (0,c.diffusion_steps-1):
                        torch.manual_seed(seed);times=torch.tensor([t],device=device)
                        noisy=diffusion.q_sample(target/model.scale,times)
                        pred=model(noisy,times,past,trajectory,ref,mask_past=False)*model.scale
                        if not torch.isfinite(pred).all():raise FloatingPointError('Nonfinite AMASS development prediction')
                        probes.append(dict(seed=seed,timestep=t,mse=float((pred-target).square().mean())))
                mean=sum(p['mse'] for p in probes)/len(probes);values.append(mean)
                rows.append(dict(subset=subset,path=name,reference_length=size,content_start=size,mse=mean,probes=probes))
            subsets[subset]=sum(values)/len(values)
    if not subsets:raise ValueError('No AMASS development probes')
    return dict(protocol_sha256=identity(protocol),purpose='Held-out source-folder denoising; not a final-test or rollout metric',
        macro_mse=sum(subsets.values())/len(subsets),per_subset_mse=subsets,clips=rows)
