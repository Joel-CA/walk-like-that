"""Bounded diagnostic-only masking continuation with immutable parent provenance."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import Config
from .data.dataset import MotionDataset, AMASSDataset, CrossMotionDataset, collate_motion
from .data.reproduction_protocol import json_hash
from .data.preprocess_amass import file_hash, identity
from .models.diffusion_model import MotionModel
from .models.gaussian_diffusion import GaussianDiffusion
from .models.losses import motion_loss, validate_objective_checkpoint, resolve_foot_indices
from .utils.experiment import ExperimentLogger, WandbOptions


def state_digest(value):
    """Device-independent digest of nested model/optimizer/batch state."""
    h=hashlib.sha256()
    def visit(x):
        if torch.is_tensor(x):
            a=x.detach().cpu().contiguous();h.update(str((str(a.dtype),tuple(a.shape))).encode());h.update(a.numpy().tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=lambda k:(type(k).__name__,str(k))):visit(k);visit(x[k])
        elif isinstance(x,(list,tuple)):
            h.update(type(x).__name__.encode())
            for item in x:visit(item)
        else:h.update((type(x).__name__+':'+repr(x)+';').encode())
    visit(value);return h.hexdigest()


def require(condition,message):
    if not condition:raise ValueError(message)


def validate_parent(saved,protocol,partition,cache_hash,data_hash,parent_hash,expected):
    require(parent_hash==expected['sha256'],'Parent checkpoint hash differs')
    require(not saved.get('diagnostic_only',True),'Diagnostic/unknown parent cannot initialize pilot')
    require(saved.get('epoch')==expected['epoch'] and saved.get('step')==expected['step'],'Parent epoch/step differs')
    c=Config(**saved['config']);require(c.loss_version=='camdm_adapted_v1','Pilot requires versioned objective')
    validate_objective_checkpoint(saved,c)
    require(c.to_dict()==protocol['config'],'Original parent configuration differs from frozen data protocol')
    require(saved['data_protocol_sha256']==json_hash(protocol),'Parent data protocol differs')
    require(saved['dataset_sha256']==data_hash==protocol['data_sha256'],'Parent dataset differs')
    require(saved['joint_protocol']==expected['joint_protocol'],'Parent joint protocol differs')
    require(saved['joint_protocol']['partition_sha256']==identity(partition),'Parent AMASS partition differs')
    require(saved['joint_protocol']['amass_manifest_sha256']==cache_hash==partition['cache_manifest_sha256'],'Parent AMASS cache differs')
    require(saved.get('holdout_styles')==protocol['holdout_styles'],'Parent holdout styles differ')
    require(saved.get('optimizer') and saved['optimizer']['state'],'Missing parent optimizer state')
    require(all(torch.isfinite(t).all() for t in saved['model'].values() if torch.is_tensor(t)),'Nonfinite model state')
    for state in saved['optimizer']['state'].values():
        require(all(torch.isfinite(v).all() for v in state.values() if torch.is_tensor(v)),'Nonfinite Adam state')
        require(int(state['step'])==saved['step'],'Adam update count differs from parent')
    return c


def runtime_config(parent,delta):
    require(set(delta)=={'past_mask_prob'},'Only history masking may change')
    require(delta['past_mask_prob'] in (.15,.30),'Unapproved masking arm')
    c=Config(**parent.to_dict());c.past_mask_prob=delta['past_mask_prob'];return c


def restore(saved,config,device):
    model=MotionModel(len(saved['parents']),config).to(device);model.load_state_dict(saved['model'])
    optimizer=torch.optim.Adam(model.parameters(),lr=config.learning_rate);optimizer.load_state_dict(copy.deepcopy(saved['optimizer']))
    require(state_digest(model.state_dict())==state_digest(saved['model']),'Model restore mismatch')
    require(state_digest(optimizer.state_dict())==state_digest(saved['optimizer']),'Adam restore mismatch')
    require(all(g['lr']==config.learning_rate for g in optimizer.param_groups),'Parent learning rate mismatch')
    return model,optimizer,GaussianDiffusion(config.diffusion_steps).to(device)


def rng_digest(device):
    states=[torch.get_rng_state()]
    if str(device).startswith('cuda'):states.append(torch.cuda.get_rng_state(device))
    return state_digest(states)


def train_steps(model,optimizer,diffusion,dataset,parents,budget,seed,device,output,parent_step,logger=None,control=None):
    """Exact step cap; pairing is checked before each treatment optimizer update."""
    require(isinstance(budget,int) and 1<=budget<=2000,'Pilot update budget must be 1..2000')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if str(device).startswith('cuda'):torch.cuda.manual_seed_all(seed)
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(dataset,batch_size=model.config.batch_size,shuffle=True,drop_last=False,
                      num_workers=0,collate_fn=collate_motion,generator=generator)
    require(budget<=len(loader),'Budget exceeds the single diagnostic sampling pass')
    model.train();count={'samples':0,'masked':0,'100style':0,'amass':0};mask={};records=[]
    def observe(module,args):
        mask['bits']=(args[0]==0).flatten(1).all(1).detach().cpu()
    handle=model.past.register_forward_pre_hook(observe)
    control_rows=None
    if control is not None:
        control_rows=[json.loads(line) for line in Path(control).read_text().splitlines()]
        require(len(control_rows)==budget,'Control fingerprint count differs')
    start=time.monotonic()
    try:
        with (output/'pairing.jsonl').open('x') as paired,(output/'metrics.jsonl').open('x') as metrics:
            for update,batch in enumerate(loader,1):
                if update>budget:break
                fingerprint=dict(update=update,batch_sha256=state_digest(batch),reference_sha256=state_digest((batch['style'],batch['style_mask'])))
                b={k:v.to(device) for k,v in batch.items()}
                t=torch.randint(model.config.diffusion_steps,(len(b['future']),),device=device)
                noise=torch.randn_like(b['future']);noisy=diffusion.q_sample(b['future']/model.scale,t,noise=noise)
                fingerprint.update(noise_sha256=state_digest((t,noise)),rng_before=rng_digest(device))
                if control_rows is not None:
                    require(all(control_rows[update-1][k]==v for k,v in fingerprint.items()),f'Pairing diverged before update {update}')
                pred=model(noisy,t,b['past'],b['trajectory'],b['style'],b['style_mask'])*model.scale
                fingerprint['rng_after']=rng_digest(device)
                if control_rows is not None:require(fingerprint['rng_after']==control_rows[update-1]['rng_after'],f'Forward RNG differs at {update}')
                bits=mask['bits'];fingerprint['masked_bits']=bits.tolist()
                if control_rows is not None:
                    require(all(not old or new for old,new in zip(control_rows[update-1]['masked_bits'],fingerprint['masked_bits'])), '30% mask is not a superset of paired 15% mask')
                losses=motion_loss(pred,b['future'],model.layout,b['offsets'],parents,model.config)
                require(all(torch.isfinite(v).all() for v in losses.values()),'Nonfinite pilot loss')
                optimizer.zero_grad();losses['loss'].backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                samples=len(bits);count['samples']+=samples;count['masked']+=int(bits.sum())
                for index,name in ((0,'100style'),(1,'amass')):count[name]+=int((batch['dataset_id']==index).sum())
                row=dict(update=update,global_step=parent_step+update,samples=samples,masked=int(bits.sum()),gradient_norm=float(norm),
                         **{k:float(v.detach()) for k,v in losses.items()})
                paired.write(json.dumps(fingerprint)+'\n');metrics.write(json.dumps(row)+'\n')
                if logger and logger.should_log(update):logger.log({**{'train/'+k:v for k,v in row.items()},'pilot/mask_fraction':count['masked']/count['samples']},parent_step+update)
                if update%100==0 or update==budget:
                    paired.flush();metrics.flush();print(json.dumps(dict(update=update,budget=budget,loss=row['loss'],elapsed_seconds=time.monotonic()-start,counts=count)),flush=True)
                records.append(row)
                # Do not fetch a further batch after the exact update cap.
                if update==budget:break
    finally:handle.remove()
    require(len(records)==budget,'Pilot stopped short of requested budget')
    require(count['100style']+count['amass']==count['samples'],'Invalid source sample accounting')
    for state in optimizer.state.values():require(int(state['step'])==parent_step+budget,'Adam step budget differs')
    return dict(updates=budget,final_step=parent_step+budget,counts=count,observed_mask_fraction=count['masked']/count['samples'],
                elapsed_seconds=time.monotonic()-start,pairing_sha256=file_hash(output/'pairing.jsonl'),
                mean_losses={k:sum(r[k]*r['samples'] for r in records)/count['samples'] for k in ('loss','reconstruction','velocity','geometry','consistency','foot')})



def diagnostic_checkpoint(saved,model,optimizer,config,provenance,result,wandb):
    require(result['final_step']==saved['step']+result['updates'] and 1<=result['updates']<=2000,'Invalid checkpoint update attestation')
    checkpoint={k:copy.deepcopy(saved[k]) for k in ('parents','joint_names','offsets','styles','holdout_styles','objective','dataset_sha256','data_protocol_sha256','joint_protocol')}
    checkpoint.update(model=model.state_dict(),optimizer=optimizer.state_dict(),config=config.to_dict(),epoch=saved['epoch'],step=result['final_step'],
        diagnostic_only=True,pilot={**provenance,**result},wandb=wandb)
    return checkpoint


def validate_plan(p):
    require(set(p)=={'version','checkpoint','parent','style_data','style_protocol','amass_data','amass_protocol','output_root','updates','arms','wandb'},'Unknown/missing pilot plan fields')
    require(p['version']=='history_mask_pilot_v1' and p['updates']==2000,'Unapproved pilot/budget')
    expected=[dict(name=f'seed{s}_mask{int(prob*100):03d}',seed=s,delta={'past_mask_prob':prob},control=f'seed{s}_mask015' if prob==.30 else None)
              for s in (4021,4022) for prob in (.15,.30)]
    require(p['arms']==expected,'Unapproved arms, seeds or optimization delta')
    require(p['parent']['epoch']==99 and p['parent']['step']==1875400,'Unexpected baseline')
    require(p['parent']['sha256']=='3aac342b6b27639a908da579bae40049e0c36d7f096a52297727c1e48d35ab47','Unapproved parent checkpoint')


def run(plan_path,arm_index,expected_plan_hash,device='cuda'):
    require(file_hash(plan_path)==expected_plan_hash,'Pilot plan changed')
    p=json.loads(plan_path.read_text());validate_plan(p);require(0<=arm_index<len(p['arms']),'Invalid arm index')
    source=plan_path.parent.resolve();source_hashes=source/'source_hashes.json'
    for name,h in json.loads(source_hashes.read_text()).items():
        path=(source/name).resolve();require(path.is_relative_to(source) and file_hash(path)==h,'Source snapshot changed: '+name)
    if device.startswith('cuda'):
        require(torch.cuda.is_available(),'CUDA unavailable')
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','2')))
    arm=p['arms'][arm_index];root=Path(p['output_root']).resolve();out=root/arm['name']
    require(not out.exists(),'Pilot output already exists; refusing duplicate/restart')
    require(not Path(p['checkpoint']).resolve().is_relative_to(root),'Parent checkpoint must be outside pilot output')
    protocol=json.loads(Path(p['style_protocol']).read_text());partition=json.loads(Path(p['amass_protocol']).read_text())
    parent_hash=file_hash(p['checkpoint']);saved=torch.load(p['checkpoint'],map_location='cpu',weights_only=False)
    base=validate_parent(saved,protocol,partition,file_hash(Path(p['amass_data'])/'manifest.json'),file_hash(p['style_data']),parent_hash,p['parent'])
    # Validate original frozen protocol before constructing a separate runtime config.
    styled=MotionDataset(p['style_data'],base,manifest=protocol)
    require(saved['parents']==styled.parents and saved['joint_names']==styled.data['joint_names'],'Parent skeleton differs')
    require(np.allclose(saved['offsets'],styled.motions[0]['offsets'],atol=1e-6,rtol=0),'Parent offsets differ')
    amass=AMASSDataset(p['amass_data'],base,stride=saved['joint_protocol']['stride'],partition=partition,
                      offsets=styled.motions[0]['offsets'],parents=styled.parents)
    dataset=CrossMotionDataset(styled,amass,sampling_mode=saved['joint_protocol']['sampling_mode'],amass_ratio=saved['joint_protocol']['amass_ratio'])
    dataset.set_epoch(saved['epoch']+1)
    c=runtime_config(base,arm['delta']);c.foot_indices=resolve_foot_indices(c,saved['joint_names'])
    model,optimizer,diffusion=restore(saved,c,device)
    restored=dict(model_sha256=state_digest(model.state_dict()),optimizer_sha256=state_digest(optimizer.state_dict()))
    control=None
    if arm['control']:
        control_dir=root/arm['control'];receipt=json.loads((control_dir/'completed.json').read_text())
        require(receipt['plan_sha256']==expected_plan_hash and receipt['seed']==arm['seed'] and receipt['updates']==p['updates'],'Paired control receipt differs')
        require(receipt['restored']==restored,'Paired parent restoration differs')
        require(receipt['checkpoint_sha256']==file_hash(control_dir/'pilot.pt'),'Control checkpoint changed')
        control=control_dir/'pairing.jsonl';require(file_hash(control)==receipt['pairing_sha256'],'Control fingerprints changed')
    out.mkdir(parents=True,exist_ok=False)
    provenance=dict(version=p['version'],plan_sha256=expected_plan_hash,source_hashes_sha256=file_hash(source_hashes),parent_sha256=parent_hash,
        seed=arm['seed'],config_delta=arm['delta'],parent_epoch=saved['epoch'],parent_step=saved['step'],updates=p['updates'],
        restored=restored,diagnostic_only=True,torch_version=torch.__version__,cuda_version=torch.version.cuda,
        device=torch.cuda.get_device_name(0) if device.startswith('cuda') else device,
        backend='deterministic math attention shared by both arms; production defaults unchanged',
        slurm_job_id=os.environ.get('SLURM_JOB_ID'),parent_data_protocol_sha256=saved['data_protocol_sha256'],joint_protocol=saved['joint_protocol'])
    (out/'started.json').write_text(json.dumps(provenance,indent=2)+'\n')
    opts=WandbOptions(**p['wandb'],name='mask-pilot-v1-'+arm['name'])
    with ExperimentLogger(opts,out,'history-mask-pilot',{**provenance,'runtime_config':c.to_dict()}) as logger:
        (out/'wandb.json').write_text(json.dumps(logger.metadata,indent=2)+'\n')
        result=train_steps(model,optimizer,diffusion,dataset,saved['parents'],p['updates'],arm['seed'],device,out,saved['step'],logger,control)
        checkpoint=diagnostic_checkpoint(saved,model,optimizer,c,provenance,result,logger.metadata)
        torch.save(checkpoint,out/'pilot.pt.tmp');(out/'pilot.pt.tmp').replace(out/'pilot.pt')
        logger.checkpoint(out/'pilot.pt',result['final_step'])
        (out/'training_complete.json').write_text(json.dumps({**provenance,**result,'checkpoint_sha256':file_hash(out/'pilot.pt')},indent=2)+'\n')
        # Frozen development diagnostics only, after all optimizer updates have stopped.
        from .evaluation.reproduction_validation import evaluate_development
        from .evaluation.amass_development import evaluate_amass_development
        from .evaluation.training_preview import training_preview
        sr=evaluate_development(model,diffusion,styled.data,protocol)
        ar=evaluate_amass_development(model,diffusion,p['amass_data'],partition)
        (out/'development.json').write_text(json.dumps(dict(style=sr,amass=ar),indent=2)+'\n')
        logger.log({'development/style_mse':sr['macro_mse'],'development/amass_mse':ar['macro_mse']},result['final_step'])
        preview_data=dict(styled.data,motions=styled.data['development_motions'])
        training_preview(model,diffusion,preview_data,out/'preview',1,styles=['Neutral','Zombie','Aeroplane','Dinosaur'],seconds=3,seed=2026)
        # Relabel the legacy preview index so a partial pilot is not called a completed epoch.
        from .evaluation.training_preview import render_comparison
        with np.load(out/'preview/epoch_0001.npz') as preview:
            positions=[[preview[f'{row}_{col}'].copy() for col in range(4)] for row in range(3)]
        names=['Neutral','Zombie','Aeroplane','Dinosaur']
        titles=[[f'{name}: {kind}' for name in names] for kind in ('reference','matched history','common history')]
        render_comparison(positions,titles,saved['parents'],out/'preview/epoch_0001.gif',c.fps,
                          f"Mask pilot | seed {arm['seed']} | mask {c.past_mask_prob} | +{p['updates']} updates")
        logger.video('preview/styles',out/'preview/epoch_0001.gif',result['final_step'])
    require(file_hash(p['checkpoint'])==parent_hash,'Parent file changed during pilot')
    receipt={**provenance,**result,'checkpoint_sha256':file_hash(out/'pilot.pt'),'status':'complete','wandb':logger.metadata,
             'development':dict(style_mse=sr['macro_mse'],amass_mse=ar['macro_mse'])}
    (out/'completed.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',required=True,type=Path)
    parser.add_argument('--arm',required=True,type=int);parser.add_argument('--plan-sha256',required=True);parser.add_argument('--device',default='cuda')
    a=parser.parse_args();run(a.plan,a.arm,a.plan_sha256,a.device)
