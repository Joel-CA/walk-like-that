"""Bounded, paired seen-style memorization diagnostic; never production training."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import pickle
import random
import time

import numpy as np
import torch

from .benchmark import digest, evaluation_state
from .source_roundtrip import canonical_name
from .reference_diagnostics import native_commands
from .training_preview import render_comparison
from ..config.default import Config
from ..data.motion_repr import MotionLayout, heading, yaw_matrix
from ..demo import motion_features
from ..inference.rollout import rollout, command_trajectory
from ..models.diffusion_model import MotionModel
from ..models.gaussian_diffusion import GaussianDiffusion
from ..models.losses import motion_loss
from ..utils.experiment import ExperimentLogger, add_wandb_arguments, pop_wandb_options


def prepare(data, config, spec, device='cpu'):
    """Freeze full ten-second targets and every overlapping training context."""
    for key in ('fps','past_frames','future_frames','diffusion_steps'):
        if getattr(config,key) != spec[key]:raise ValueError(f'Protocol mismatch: {key}')
    if data['fps'] != config.fps:raise ValueError('Dataset FPS mismatch')
    motions={canonical_name(m['filename']):m for m in data['motions']}
    if len(motions)!=len(data['motions']):raise ValueError('Ambiguous canonical filenames')
    parents=data['parent_indices'];layout=MotionLayout(len(parents));samples=[];windows=[];segments=[]
    fingerprint=hashlib.sha256(json.dumps({'segments':spec['segments'],'parents':parents,
                'joint_names':data['joint_names'],'fps':data['fps']},sort_keys=True).encode())
    for index,row in enumerate(spec['segments']):
        m=motions[row['filename']]
        if m['style_name']!=row['style'] or row['style'] in data['holdout_styles']:
            raise ValueError('Diagnostic target must be a matching seen style')
        a,b=row['start'],row['reference_start']; n=len(m['global_root_positions'])
        size=config.past_frames+spec['horizon']; refsize=row['reference_length']
        if not (0<=a<a+size<=n and 0<=b<b+refsize<=n and (b+refsize<=a or a+size<=b)):
            raise ValueError('Reference and full target must be disjoint and in bounds')
        for key in ('global_root_positions','local_joint_rotations'):
            for start,count in ((a,size),(b,refsize)):
                fingerprint.update(np.ascontiguousarray(m[key][start:start+count]).tobytes())
        fingerprint.update(np.ascontiguousarray(m['offsets']).tobytes())
        reference=motion_features(m,parents,b,refsize).to(device)
        content=motion_features(m,parents,a,size,config.past_frames-1).to(device)
        segments.append(dict(row=row,content=content,reference=reference,
                             commands=native_commands(content,layout,config.past_frames,config.fps)))
        for relative in range(0,size-config.past_frames-config.future_frames+1,spec['window_stride']):
            x=motion_features(m,parents,a+relative,config.past_frames+config.future_frames,config.past_frames-1).to(device)
            target=x[config.past_frames:]; yaw=heading(layout.split(target)[1])
            samples.append(dict(past=x[:config.past_frames],future=target,style=reference,
                                trajectory=torch.cat((target[:,:2],yaw.sin()[:,None],yaw.cos()[:,None]),-1),
                                offsets=torch.as_tensor(m['offsets'],device=device)))
            windows.append(dict(id=len(windows),segment=index,style=row['style'],filename=row['filename'],start=a+relative))
    if not samples:raise ValueError('No fixed training contexts')
    batch={k:torch.stack([s[k] for s in samples]) for k in samples[0]}
    return batch,windows,segments,fingerprint.hexdigest()


def noise_bank(shape, steps, seeds):
    """CPU generator makes fixed noise independent of logging/evaluation/device RNG."""
    return torch.stack([torch.randn((steps,*shape),generator=torch.Generator().manual_seed(seed)) for seed in seeds])


def exact_metrics(prediction,target,layout,names):
    """Per-example, frame-aligned errors. Never aligns a prediction to its target."""
    if prediction.shape != target.shape or prediction.ndim!=3:raise ValueError('Need equal batched target/prediction shapes')
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():raise FloatingPointError('Nonfinite exact-target input')
    root,rot,_,pos,_=layout.split(prediction); tr,rr,_,tp,_=layout.split(target)
    delta=pos-tp
    error=delta.norm(dim=-1).mean(dim=1)
    body=(yaw_matrix(heading(rot)).transpose(-1,-2)[...,None,:,:]@(pos-root[...,None,:])[...,None]).squeeze(-1)
    tb=(yaw_matrix(heading(rr)).transpose(-1,-2)[...,None,:,:]@(tp-tr[...,None,:])[...,None]).squeeze(-1)
    bd=body-tb; yaw=heading(rot)-heading(rr)
    metrics={'feature_mse':(prediction-target).square().mean(dim=(1,2)),
             'joint_error_m':error.mean(-1),'body_joint_error_m':bd.norm(dim=-1).mean(dim=(1,2)),
             'root_xy_error_m':(root[...,:2]-tr[...,:2]).norm(dim=-1).mean(1),
             'yaw_error_rad':torch.atan2(yaw.sin(),yaw.cos()).abs().mean(1)}
    arms=[i for i,name in enumerate(names) if any(s in name.lower() for s in ('shoulder','elbow','wrist'))]
    if arms:metrics['arm_joint_error_m']=error[:,arms].mean(-1)
    for i,name in enumerate(names):
        metrics[f'joint_{name}_error_m']=error[:,i]
        if 'wrist' in name.lower():
            for axis,label in enumerate(('forward','lateral','vertical')):
                metrics[f'{name}_{label}_signed_m']=bd[:,:,i,axis].mean(1)
                metrics[f'{name}_{label}_mae_m']=bd[:,:,i,axis].abs().mean(1)
    return {k:v.detach().cpu().tolist() for k,v in metrics.items()}


def summarize(rows):
    groups=defaultdict(list)
    for row in rows:
        if row['stage']=='denoise':key=f'denoise/{row["noise_bank"]}/t{row["t"]}/{row["style"]}'
        else:key=f'{row["stage"]}/{row["setting"]}/{row["style"]}'
        groups[key].append(row)
    return {f'{group}/{k}':float(np.mean([r['metrics'][k] for r in subset]))
            for group,subset in groups.items() for k in subset[0]['metrics']}


def evaluate(model,diffusion,batch,windows,segments,data,spec,output,video=True):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    device=next(model.parameters()).device; c=model.config; layout=model.layout; rows=[]
    pictures={}; block_pictures={}
    with evaluation_state(model):
        latent=model.encode_style(batch['style'])
        for bank_name,seeds in (('train_noise',spec['train_noise_seeds']),('fresh_noise',spec['eval_noise_seeds'])):
            bank=noise_bank(batch['future'].shape,c.diffusion_steps,seeds)
            for si,seed in enumerate(seeds):
                for t in range(c.diffusion_steps):
                    for start in range(0,len(windows),spec['batch_size']):
                        end=min(start+spec['batch_size'],len(windows)); target=batch['future'][start:end]
                        times=torch.full((end-start,),t,device=device,dtype=torch.long)
                        noisy=diffusion.q_sample(target/model.scale,times,bank[si,t,start:end].to(device))
                        pred=model(noisy,times,batch['past'][start:end],batch['trajectory'][start:end],latent=latent[start:end])*model.scale
                        metrics=exact_metrics(pred,target,layout,data['joint_names'])
                        for j,window in enumerate(windows[start:end]):
                            rows.append({**window,'stage':'denoise','noise_bank':bank_name,'seed':seed,'t':t,
                                         'metrics':{k:v[j] for k,v in metrics.items()}})
            del bank
        for index,seg in enumerate(segments):
            style=seg['row']['style']; content=seg['content']; history=content[:c.past_frames]
            target=content[c.past_frames:]; reference=seg['reference']; commands=seg['commands']
            z=model.encode_style(reference[None]);trajectory=command_trajectory(commands,c.fps)
            target_pos=layout.split(target)[3].cpu().numpy()
            pictures[(index,'target')]=target_pos
            refpos=layout.split(reference)[3].cpu().numpy()
            pictures[(index,'reference')]=np.tile(refpos,(int(np.ceil(len(target)/len(refpos))),1,1))[:len(target)]
            block_pictures[(index,'target')]=target_pos[:c.future_frames]
            for seed in spec['eval_noise_seeds']:
                for sw,pw in spec['guidance']:
                    setting=f'bias_{sw:g}_{pw:g}'
                    torch.manual_seed(seed)
                    block=diffusion.sample(model,history[None],trajectory[:c.future_frames][None],z,sw,pw)[0]
                    metrics=exact_metrics(block[None],target[:c.future_frames][None],layout,data['joint_names'])
                    rows.append({'stage':'sampled_block','segment':index,'style':style,'seed':seed,'setting':setting,
                                 'metrics':{k:v[0] for k,v in metrics.items()}})
                    if seed==spec['eval_noise_seeds'][0]:block_pictures[(index,setting)]=layout.split(block)[3].cpu().numpy()
                    np.savez_compressed(output/f'{style}_{setting}_seed{seed}_block.npz',features=block.cpu().numpy(),target=target[:c.future_frames].cpu().numpy())
                    for correction in spec['rollout_correction']:
                        full_setting=f'{setting}_correction_{int(correction)}'
                        torch.manual_seed(seed)
                        result=rollout(model,diffusion,history,reference,commands,sw,pw,correction=correction)
                        generated=result['features']
                        metrics=exact_metrics(generated[None],target[None],layout,data['joint_names'])
                        values={k:v[0] for k,v in metrics.items()}
                        for seconds in (1,3,10):
                            end=round(seconds*c.fps)
                            if end<=len(target):
                                tail=exact_metrics(generated[None,end-c.fps:end],target[None,end-c.fps:end],layout,data['joint_names'])
                                values[f'joint_error_at_{seconds}s_m']=tail['joint_error_m'][0]
                        rows.append({'stage':'rollout','segment':index,'style':style,'seed':seed,'setting':full_setting,'metrics':values})
                        if seed==spec['eval_noise_seeds'][0]:pictures[(index,full_setting)]=layout.split(generated)[3].cpu().numpy()
                        np.savez_compressed(output/f'{style}_{full_setting}_seed{seed}.npz',features=generated.cpu().numpy(),target=target.cpu().numpy(),commands=commands.cpu().numpy())
    metrics=summarize(rows)
    if not all(np.isfinite(v) for v in metrics.values()):raise FloatingPointError('Nonfinite diagnostic summary')
    expected=len(windows)*c.diffusion_steps*(len(spec['train_noise_seeds'])+len(spec['eval_noise_seeds']))
    if sum(r['stage']=='denoise' for r in rows)!=expected:raise ValueError('Incomplete denoising evaluation')
    report={'records':rows,'metrics':metrics,'windows':windows,'protocol':spec,'denoising_predictions':expected,
            'sampled_blocks':sum(r['stage']=='sampled_block' for r in rows),
            'rollouts':sum(r['stage']=='rollout' for r in rows),
            'caveat':'Exact-target diagnostic, not motion quality/style accuracy; stochastic samples need not match one recorded phase.'}
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if video:
        settings=['target','reference']+[f'bias_{sw:g}_{pw:g}_correction_{int(correction)}'
                   for sw,pw in spec['guidance'] for correction in spec['rollout_correction']]
        render_comparison([[pictures[(i,s)] for i in range(len(segments))] for s in settings],
            [[f'{seg["row"]["style"]}: {s}' for seg in segments] for s in settings],data['parent_indices'],
            output/'rollouts.gif',c.fps,'Exact target / separate reference (looped) / native-command rollout | seed 101')
        settings=['target']+[f'bias_{sw:g}_{pw:g}' for sw,pw in spec['guidance']]
        render_comparison([[block_pictures[(i,s)] for i in range(len(segments))] for s in settings],
            [[f'{seg["row"]["style"]}: {s}' for seg in segments] for s in settings],data['parent_indices'],
            output/'blocks.gif',c.fps,'First sampled block versus exact recorded target | seed 101')
    return report


def gates(baseline,final,spec):
    result={}; highest=spec['diffusion_steps']-1
    for row in spec['segments']:
        style=row['style']
        for bank in ('train_noise','fresh_noise'):
            keys=[f'denoise/{bank}/t{t}/{style}/feature_mse' for t in range(spec['diffusion_steps'])]
            a=np.mean([baseline['metrics'][k] for k in keys]); b=np.mean([final['metrics'][k] for k in keys])
            result[f'{style}/{bank}/mse_ratio']={'value':float(b/a),'limit':spec['gates']['mse_ratio_max'],'pass':bool(b<=a*spec['gates']['mse_ratio_max'])}
        key=f'denoise/fresh_noise/t{highest}/{style}/joint_error_m'
        value=final['metrics'][key]
        result[f'{style}/fresh_high_noise_joint_error_m']={'value':value,'limit':spec['gates']['joint_error_max_m'],'pass':value<=spec['gates']['joint_error_max_m']}
    return result


def run(data_path,checkpoint,protocol,output,variant,device='cpu',wandb_options=None,video=True):
    spec=json.loads(Path(protocol).read_text()); output=Path(output)
    if (output/'started.json').exists():raise ValueError('Refusing to overwrite an existing diagnostic run')
    if variant not in ('full','reconstruction'):raise ValueError('Unknown objective')
    if digest(checkpoint)!=spec['checkpoint_sha256']:raise ValueError('Starting checkpoint checksum mismatch')
    data_sha=digest(data_path)
    if data_sha not in spec['allowed_data_sha256']:raise ValueError('Dataset checksum mismatch')
    with open(data_path,'rb') as f:data=pickle.load(f)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if saved['epoch']+1!=spec['checkpoint_epoch'] or saved['step']!=spec['checkpoint_step']:raise ValueError('Unexpected source progress')
    if saved['parents']!=data['parent_indices'] or saved['joint_names']!=data['joint_names']:raise ValueError('Skeleton mismatch')
    config=Config(**{**saved['config'],'dropout':spec['dropout'],'past_mask_prob':spec['past_mask_prob'],'learning_rate':spec['learning_rate']})
    config.foot_indices=[i for i,name in enumerate(data['joint_names']) if any(s in name.lower() for s in ('ankle','foot'))]
    model=MotionModel(len(saved['parents']),config).to(device);model.load_state_dict(saved['model'])
    diffusion=GaussianDiffusion(config.diffusion_steps).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=spec['learning_rate'])
    batch,windows,segments,fingerprint=prepare(data,config,spec,device)
    if fingerprint!=spec['selected_data_sha256']:raise ValueError('Selected input tensor checksum mismatch')
    bank=noise_bank(batch['future'].shape,config.diffusion_steps,spec['train_noise_seeds']).to(device)
    schedule=torch.Generator().manual_seed(spec['seed'])
    indices=torch.randint(bank.shape[0]*bank.shape[1]*bank.shape[2],(spec['updates'],spec['batch_size']),generator=schedule)
    provenance={'checkpoint_sha256':digest(checkpoint),'dataset_sha256':data_sha,'selected_data_sha256':fingerprint,
                'protocol_sha256':digest(protocol),'schedule_sha256':hashlib.sha256(indices.numpy().tobytes()).hexdigest(),
                'variant':variant,'optimizer':'fresh Adam, no inherited moments','source_epoch':spec['checkpoint_epoch'],
                'source_step':spec['checkpoint_step'],'windows':len(windows),'torch_version':torch.__version__,
                'device':str(device),'gpu':torch.cuda.get_device_name(device) if str(device).startswith('cuda') else None,
                'source_loss_weights':{k:getattr(config,k) for k in ('velocity_weight','consistency_weight','foot_weight','foot_contact_mode')}}
    output.mkdir(parents=True,exist_ok=True)
    (output/'started.json').write_text(json.dumps(provenance,indent=2)+'\n')
    history=[]; baseline=None; started=time.perf_counter()
    with ExperimentLogger(wandb_options,output,'overfit-diagnostic',{**provenance,'protocol':spec}) as logger:
        random.seed(spec['seed']);np.random.seed(spec['seed']);torch.manual_seed(spec['seed'])
        model.train()
        for update in range(spec['updates']+1):
            if update in spec['checkpoints']:
                directory=output/f'update_{update:05d}'
                report=evaluate(model,diffusion,batch,windows,segments,data,spec,directory,video)
                report.update(provenance=provenance,updates=update,wandb=logger.metadata)
                (directory/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
                logger.log({f'diagnostic/{k}':v for k,v in report['metrics'].items()},update)
                if video:
                    logger.video('preview/native_rollouts',directory/'rollouts.gif',update)
                    logger.video('preview/exact_blocks',directory/'blocks.gif',update)
                if baseline is None:baseline=report
                print(f'Evaluated update {update}: {report["denoising_predictions"]} denoising predictions, {report["rollouts"]} rollouts',flush=True)
                if update:
                    ckpt={**saved,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'config':config.to_dict(),
                          'step':saved['step']+update,'diagnostic_only':True,'diagnostic_updates':update,'diagnostic_provenance':provenance,
                          'wandb':logger.metadata,'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),
                          'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
                    torch.save(ckpt,output/f'update_{update:05d}.pt');logger.checkpoint(output/f'update_{update:05d}.pt',update)
                if update==spec['updates']:
                    (output/'training_history.json').write_text(json.dumps(history,indent=2,allow_nan=False)+'\n')
                    decisions=gates(baseline,report,spec)
                    result={'status':'complete','updates':update,'elapsed_seconds':time.perf_counter()-started,
                            'gates':decisions,'denoising_gate_pass':all(v['pass'] for v in decisions.values()),
                            'provenance':provenance,'wandb':logger.metadata,
                            'next_step':'Review source, denoising, block and rollout results before any production sweep.'}
                    (output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
                    logger.log({'diagnostic/denoising_gate_pass':int(result['denoising_gate_pass'])},update)
                    break
            flat=indices[update].to(device); n=len(windows); t=(flat//n)%config.diffusion_steps; si=flat//(n*config.diffusion_steps); wi=flat%n
            target=batch['future'][wi]
            noisy=diffusion.q_sample(target/model.scale,t,bank[si,t,wi])
            prediction=model(noisy,t,batch['past'][wi],batch['trajectory'][wi],batch['style'][wi])*model.scale
            losses=motion_loss(prediction,target,model.layout,batch['offsets'][wi],data['parent_indices'],config)
            objective=losses['loss'] if variant=='full' else losses['reconstruction']
            if not all(torch.isfinite(v) for v in losses.values()):raise FloatingPointError('Nonfinite training loss')
            optimizer.zero_grad();objective.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            values={'update':update+1,'objective':float(objective.detach()),'gradient_norm':float(norm),
                    **{k:float(v.detach()) for k,v in losses.items()}}
            history.append(values)
            if (update+1)%50==0:
                averages={k:float(np.mean([h[k] for h in history[-50:]])) for k in values if k!='update'}
                logger.log({f'train_50_updates/{k}':v for k,v in averages.items()},update+1)
                (output/'training_history.json').write_text(json.dumps(history,indent=2,allow_nan=False)+'\n')
                print(f'Update {update+1}/{spec["updates"]}: objective={averages["objective"]:.7f} reconstruction={averages["reconstruction"]:.7f}',flush=True)
    return output/'result.json'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',dest='data_path',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--protocol',required=True);p.add_argument('--output',required=True)
    p.add_argument('--variant',choices=('full','reconstruction'),required=True);p.add_argument('--device',default='cpu')
    p.add_argument('--no-video',action='store_true');add_wandb_arguments(p)
    a=vars(p.parse_args());a['wandb_options']=pop_wandb_options(a);a['video']=not a.pop('no_video')
    run(**a)


if __name__=='__main__':main()
