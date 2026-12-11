"""Compare a 100STYLE-only baseline with joint training on frozen diagnostic inputs."""
import argparse,csv,json,pickle
from pathlib import Path
import numpy as np
import torch
from walk_like_that.train_diffusion import load_checkpoint
from walk_like_that.data.dataset import MotionDataset
from walk_like_that.data.preprocess_amass import file_hash
from walk_like_that.demo import motion_features
from walk_like_that.evaluation.source_roundtrip import canonical_name
from walk_like_that.evaluation.style_blend_sweep import posture,save_csv
from walk_like_that.evaluation.training_preview import render_comparison
from walk_like_that.evaluation.reproduction_validation import evaluate_development
from walk_like_that.evaluation.amass_development import evaluate_amass_development
from walk_like_that.data.motion_repr import forward_kinematics
from walk_like_that.inference.rollout import rollout


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--device',default='cpu');args=p.parse_args()
 out=Path(args.output);prior=Path('runs/joint_progress_20261103');out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
 spec=json.loads((prior/'manifest.json').read_text());style_protocol=json.loads(Path('experiments/reproduction/diffusion_all100_local.json').read_text())
 amass_protocol=json.loads((out/'amass_protocol.json').read_text())
 checkpoint=Path('runs/cluster/reproduction_all100_v1/demo/epoch100.pt')
 model,diffusion,saved=load_checkpoint(checkpoint,args.device)
 joint=torch.load(prior/'checkpoints/epoch_0034.pt',map_location='cpu',weights_only=False)
 assert saved['parents']==joint['parents'] and saved['joint_names']==joint['joint_names'] and np.allclose(saved['offsets'],joint['offsets'])
 assert saved['holdout_styles']==joint['holdout_styles']==[]
 diffs={k:[v,joint['config'].get(k)] for k,v in saved['config'].items() if v!=joint['config'].get(k)}
 if diffs:raise ValueError(f'Configuration confound requires review: {diffs}')
 dataset=MotionDataset('data/100style.pkl',model.config,manifest=style_protocol)
 lookup={canonical_name(m['filename']):m for m in dataset.data['motions']}
 initial=motion_features(lookup[spec['initial_history']],saved['parents'],length=model.config.past_frames,anchor=model.config.past_frames-1).to(args.device)
 refs={}
 for name in spec['references']:
  with np.load(prior/f'reference_{name}.npz') as d:refs[name]=torch.tensor(d['features'],device=args.device)
 rows=[];positions={};development={}
 with torch.inference_mode():
  for mode in ('common','matched'):
   for name,ref in refs.items():
    torch.manual_seed(spec['seed']);history=initial if mode=='common' else ref[:model.config.past_frames]
    result=rollout(model,diffusion,history,ref,torch.tensor(spec['command'],device=args.device).repeat(240,1))
    result={k:v.cpu() for k,v in result.items()};features=result['features'];assert torch.isfinite(features).all()
    np.savez_compressed(out/f'{name}_{mode}_style100.npz',**{k:v.numpy() for k,v in result.items()},parents=saved['parents'],offsets=saved['offsets'],fps=30)
    pos,_,metrics=posture(features[120:],model.layout,saved['joint_names']);positions[(name,mode)]=pos
    root,rr,rot,world,_=model.layout.split(features[120:]);fk,_=forward_kinematics(torch.cat((rr[:,None],rot),1),root,torch.as_tensor(saved['offsets']),saved['parents'])
    rows.append(dict(model='100STYLE-only epoch100',reference=name,history=mode,
      condition_error_m=float((features[120:,:2]-result['conditioned'][120:,:2]).norm(dim=-1).mean()),
      joystick_error_m=float((features[120:,:2]-result['command_trajectory'][120:,:2]).norm(dim=-1).mean()),
      fk_rms_m=float((fk-world).square().mean().sqrt()),**{k:float(v.mean()) for k,v in metrics.items()}))
    print(mode,name,'finite',flush=True)
  for label in ('style100','joint34'):
   if label=='joint34':
    del model,diffusion
    model,diffusion,_=load_checkpoint(prior/'checkpoints/epoch_0034.pt',args.device)
   sr=evaluate_development(model,diffusion,dataset.data,style_protocol)
   ar=evaluate_amass_development(model,diffusion,out/'cache',amass_protocol)
   (out/f'{label}_development.json').write_text(json.dumps(dict(style=sr,amass=ar),indent=2)+'\n')
   development[label]=dict(style_mse=sr['macro_mse'],amass_mse=ar['macro_mse'],amass_subsets=ar['per_subset_mse'])
   print(label,development[label],flush=True)
 with (prior/'metrics.csv').open() as f:
  for row in csv.DictReader(f):
   if row['epoch'] not in ('0','20','34'):continue
   label='Reference' if row['epoch']=='0' else 'Joint epoch'+row['epoch']
   rows.append(dict(model=label,**{k:float(v) if k not in ('reference','history') else v for k,v in row.items() if k!='epoch'}))
 save_csv(out/'metrics.csv',rows)
 groups={'seen':['Aeroplane','Dinosaur','Zombie'],'unseen':['Box','Jog','Gestures'],'chicken':['Chicken']}
 for group,keys in groups.items():
  for mode in ('common','matched'):
   grid=[];titles=[]
   for name in keys:
    panels=[model.layout.split(refs[name].cpu())[3].numpy(),positions[(name,mode)]]
    for e in (20,34):
     with np.load(prior/f'{name}_{mode}_epoch{e:03d}.npz') as d:panels.append(model.layout.split(torch.from_numpy(d['features'][120:]))[3].numpy())
    grid.append(panels);titles.append([name+': reference','100STYLE-only epoch100','Joint epoch20','Joint epoch34'])
   render_comparison(grid,titles,saved['parents'],out/f'{group}_{mode}.gif',30,'' if group=='chicken' else f'{mode} history | seconds 4–8 | fixed seed | 0.8 m/s')
 manifest=dict(status='complete',baseline_checkpoint_sha256=file_hash(checkpoint),baseline_epoch=saved['epoch']+1,baseline_updates=saved['step'],joint_epoch=34,joint_updates=joint['step'],configuration_differences=diffs,
  reference_manifest_sha256=file_hash(prior/'manifest.json'),development=development,
  caveats='Different training duration: baseline100 versus joint34. Diagnostic examples, one rollout seed, no classifier or physics evaluation. HumanEva references are new clips, not guaranteed new semantic motions. Same 100STYLE development and AMASS held-out probe inputs for both models.')
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 page='<meta charset="utf-8"><title>100STYLE-only versus joint training</title><style>body{font:17px system-ui;max-width:1250px;margin:30px auto;padding:0 18px;background:#f5f6f8}section{background:white;padding:18px;margin:20px 0;border-radius:12px}img{max-width:100%}td,th{padding:8px;text-align:right}summary{cursor:pointer}</style><h1>100STYLE-only versus 100STYLE + AMASS</h1><p>Columns: reference / 100STYLE-only epoch100 / joint epoch20 / joint epoch34. Same references, seed, 0.8 m/s command and history. Generated panels show seconds 4–8, not phase-aligned reference reconstruction.</p><p>The baseline is fully trained; joint training is still in progress. This is a checkpoint comparison, not a controlled dataset ablation.</p><p><a href="metrics.csv">Posture measurements</a> · <a href="manifest.json">Provenance and development scores</a></p>'
 page+='<section><h2>Identical development probes</h2><table><tr><th>Model</th><th>100STYLE MSE</th><th>AMASS MSE</th></tr>'
 for label,r in development.items():page+=f'<tr><td>{label}</td><td>{r["style_mse"]:.6f}</td><td>{r["amass_mse"]:.6f}</td></tr>'
 page+='</table><p>Denoising scores are not style accuracy or physical realism.</p></section>'
 for group in groups:page+=f'<section><h2>{group.title()}</h2><h3>Common Neutral history</h3><img src="{group}_common.gif"><details><summary>Reference-matched starting history</summary><img src="{group}_matched.gif"></details></section>'
 (out/'index.html').write_text(page)
 print('Complete',flush=True)

if __name__=='__main__':main()
