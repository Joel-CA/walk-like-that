"""Fixed-reference checkpoint comparisons; explicitly distinguish seen styles from novel clips."""
import argparse,json,pickle,html
from pathlib import Path
import numpy as np
import torch
from walk_like_that.train_diffusion import load_checkpoint
from walk_like_that.demo import motion_features
from walk_like_that.data.preprocess_amass import preprocess_amass_trial,file_hash
from walk_like_that.data.external_reference import load_reference
from walk_like_that.data.motion_repr import forward_kinematics
from walk_like_that.evaluation.source_roundtrip import canonical_name
from walk_like_that.evaluation.style_blend_sweep import posture,save_csv
from walk_like_that.evaluation.training_preview import render_comparison
from walk_like_that.inference.rollout import rollout


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--device',default='cpu');a=p.parse_args()
 out=Path(a.output);out.mkdir(exist_ok=True,parents=True);torch.set_num_threads(2)
 with open('data/100style.pkl','rb') as f:data=pickle.load(f)
 protocol=json.loads(Path('experiments/reproduction/diffusion_all100_local.json').read_text())
 lookup={canonical_name(m['filename']):m for m in data['motions']}
 checkpoints=[out/'checkpoints'/f'epoch_{e:04d}.pt' for e in (10,20,34)]
 saved=torch.load(checkpoints[0],map_location='cpu',weights_only=False)
 names=saved['joint_names'];parents=saved['parents'];offsets=saved['offsets'];refs={};meta={};groups={}
 for name in ('Aeroplane','Dinosaur','Zombie'):
  row=next(r for r in protocol['splits']['development'] if r['style']==name)
  m=lookup[row['filename']];ref=motion_features(m,parents,length=120)
  refs[name]=ref;groups[name]='seen';meta[name]=dict(category='seen style, reserved 100STYLE development clip',source=row['filename'],start=0,frames=len(ref))
 for name,source in [('Box','HumanEva/S1/Box_1_poses.npz'),('Jog','HumanEva/S1/Jog_1_poses.npz'),('Gestures','HumanEva/S1/Gestures_1_poses.npz')]:
  path=Path('data/amass/extracted')/source
  r=preprocess_amass_trial(path,body_model_dir='data/body_models/smplh',names=names,parents=parents,offsets=offsets)
  # Fixed middle reference, avoiding capture warm-up. No checkpoint-dependent selection.
  start=max(0,(len(r['features'])-120)//2)
  refs[name]=motion_features(dict(local_joint_rotations=r['local_quaternions'],global_root_positions=r['global_root_positions'],offsets=r['offsets']),parents,start=start,length=120)
  groups[name]='unseen';meta[name]=dict(category='unseen HumanEva reference; not a held-out semantic label benchmark',source=source,source_sha256=file_hash(path),start=start,frames=len(refs[name]))
 refs['Chicken']=load_reference('runs/chicken_walk_20261030_v1/custom.npz',saved);groups['Chicken']='chicken'
 meta['Chicken']=dict(category='personal unseen video reference; previously inspected development example',source='experiments/chicken_walk.mp4',reference_sha256=file_hash('runs/chicken_walk_20261030_v1/custom.npz'),start=0,frames=len(refs['Chicken']))
 neutral_row=next(r for r in protocol['splits']['development'] if r['style']=='Neutral');neutral=lookup[neutral_row['filename']]
 initial=motion_features(neutral,parents,length=saved['config']['past_frames'],anchor=saved['config']['past_frames']-1)
 manifest=dict(status='running',seconds=8,display_seconds=[4,8],seed=20261103,command=[.8,0,0],attention=[2,-1],
  initial_history=neutral_row['filename'],references=meta,checkpoints=[],limitations='Kinematic denoising/rollout diagnostics, not physics. All100 contains all named styles. HumanEva clips are new references but semantic motions may resemble training data. No model selection or final-test claims.')
 metrics=[];positions={}
 for name,ref in refs.items():
  np.savez_compressed(out/f'reference_{name}.npz',features=ref.numpy(),parents=parents,offsets=offsets,fps=30)
  _,_,values=posture(ref,model_layout(saved),names)
  metrics.append(dict(epoch=0,reference=name,history='reference',condition_error_m=0.,joystick_error_m=0.,fk_rms_m=0.,**{k:float(v.mean()) for k,v in values.items()}))
 with torch.inference_mode():
  for path in checkpoints:
   model,diffusion,s=load_checkpoint(path,a.device);epoch=s['epoch']+1
   assert s['joint_protocol']==saved['joint_protocol'] and s['holdout_styles']==[]
   assert s['parents']==parents and s['joint_names']==names and np.allclose(s['offsets'],offsets)
   manifest['checkpoints'].append(dict(epoch=epoch,step=s['step'],path=str(path),sha256=file_hash(path),joint_protocol=s['joint_protocol']))
   for mode in ('common','matched'):
    for name,ref in refs.items():
     seed=initial if mode=='common' else ref[:model.config.past_frames]
     torch.manual_seed(20261103)
     r=rollout(model,diffusion,seed.to(a.device),ref.to(a.device),torch.tensor([.8,0.,0.],device=a.device).repeat(240,1))
     r={k:v.cpu() for k,v in r.items()};features=r['features'];assert torch.isfinite(features).all()
     np.savez_compressed(out/f'{name}_{mode}_epoch{epoch:03d}.npz',**{k:v.numpy() for k,v in r.items()},reference=ref.numpy(),parents=parents,offsets=offsets,fps=30)
     pos,_,values=posture(features[120:],model.layout,names);positions[(name,mode,epoch)]=pos
     root,rr,joints,world,_=model.layout.split(features[120:]);fk,_=forward_kinematics(torch.cat((rr[:,None],joints),1),root,torch.as_tensor(offsets),parents)
     metrics.append(dict(epoch=epoch,reference=name,history=mode,
       condition_error_m=float((features[120:,:2]-r['conditioned'][120:,:2]).norm(dim=-1).mean()),
       joystick_error_m=float((features[120:,:2]-r['command_trajectory'][120:,:2]).norm(dim=-1).mean()),
       fk_rms_m=float((fk-world).square().mean().sqrt()),**{k:float(v.mean()) for k,v in values.items()}))
     print(f'epoch {epoch} {mode} {name}: finite',flush=True)
   del model,diffusion
 save_csv(out/'metrics.csv',metrics)
 for group in ('seen','unseen','chicken'):
  for mode in ('common','matched'):
   keys=[k for k in refs if groups[k]==group];grid=[];titles=[]
   for name in keys:
    grid.append([model_layout(saved).split(refs[name])[3].numpy()]+[positions[(name,mode,e)] for e in (10,20,34)])
    titles.append([f'{name}: reference']+[f'{name}: epoch {e}' for e in (10,20,34)])
   render_comparison(grid,titles,parents,out/f'{group}_{mode}.gif',30,'' if group=='chicken' else f'{group} | {mode} history | generated seconds 4–8 | fixed noise | 0.8 m/s')
 manifest['status']='complete';(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 sections=[]
 for group,title in [('seen','Seen styles'),('unseen','Unseen HumanEva references'),('chicken','Your chicken walk')]:
  sections.append(f'<section><h2>{title}</h2><p>Columns: recorded reference, epoch 10, epoch 20, epoch 34. Generated motion shows seconds 4–8; phases are not synchronized to the reference.</p><h3>Common Neutral history</h3><img src="{group}_common.gif"><details><summary>Show reference-matched history</summary><p>Initial history comes from the reference. This can preserve its posture even with weak style conditioning.</p><img src="{group}_matched.gif"></details></section>')
 page='''<!doctype html><meta charset="utf-8"><title>Joint training progress: epochs 10, 20, 34</title><style>body{font:17px system-ui;max-width:1250px;margin:35px auto;padding:0 18px;background:#f5f6f8;color:#17212b}section{background:white;padding:20px;margin:25px 0;border-radius:12px}img{max-width:100%;height:auto}summary{cursor:pointer}video{max-width:500px;width:100%}</style><h1>100STYLE + AMASS: checkpoint progress</h1><p>Epochs 10 → 20 → 34. Same references, 0.8 m/s forward command and random seed. These are generated kinematic motions, not a physics policy.</p><p>All 100 named 100STYLE styles were trained. HumanEva is outside this run’s source collections: these are unseen reference clips, not proof of generalization to an unseen semantic style. The chicken clip is a personal development example.</p><p><a href="metrics.csv">Measurements (CSV)</a> · <a href="manifest.json">Provenance</a></p>'''+''.join(sections)+'''<section><h2>Original chicken-walk video and extracted poses</h2><video controls src="../chicken_walk_20261030_v1/video_and_extracted_pose.mp4"></video></section>'''
 (out/'index.html').write_text(page)
 summarize(out)
 print('Complete:',out/'index.html',flush=True)


def model_layout(saved):
 from walk_like_that.data.motion_repr import MotionLayout
 return MotionLayout(len(saved['parents']))

def summarize(out):
 import csv
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 curves=json.loads((out/'development_curves.json').read_text())
 fig,axes=plt.subplots(1,2,figsize=(11,3.4))
 for key,label in [('development','100STYLE development'),('amass_development','AMASS development')]:
  axes[0].plot([r['epoch'] for r in curves],[r[key] for r in curves],label=label)
 for subset in curves[-1]['amass_subsets']:
  axes[1].plot([r['epoch'] for r in curves],[r['amass_subsets'][subset] for r in curves],label=subset)
 for ax in axes:
  ax.set(xlabel='Completed epoch',ylabel='Fixed denoising MSE');ax.grid(alpha=.2);ax.legend(fontsize=7)
 fig.tight_layout();fig.savefig(out/'development_curves.png',dpi=150);plt.close(fig)
 rows=list(csv.DictReader((out/'metrics.csv').open()))
 table='<table><tr><th>Chicken reference / common history</th><th>Pelvis height (m)</th><th>Wrist spacing (m)</th><th>Torso lean (deg)</th><th>Knee flexion (deg)</th></tr>'
 for r in rows:
  if r['reference']=='Chicken' and r['history'] in ('reference','common'):
   label='Reference' if r['history']=='reference' else 'Epoch '+r['epoch']
   table+='<tr><td>'+label+'</td>'+''.join('<td>'+format(float(r[k]),'.3f')+'</td>' for k in ('pelvis_height_m','wrist_separation_m','torso_forward_lean_deg','knee_flexion_deg'))+'</tr>'
 table+='</table>'
 block='<section id="measurements"><h2>Recorded development progress</h2><img src="development_curves.png"><p>AMASS MSE is nearly flat from epochs 20 to 34 (0.004700 → 0.004690); 100STYLE improves 0.003370 → 0.003176. Denoising improvement alone does not establish stronger style transfer.</p><h3>Chicken posture measurements</h3>'+table+'<p>Generated statistics cover seconds 4–8. Reference statistics cover its four-second clip. These summarize posture, not classification accuracy or a phase-aligned error.</p></section>'
 page=(out/'index.html').read_text()
 if 'id="measurements"' not in page:page=page.replace('<section>',block+'<section>',1)
 (out/'index.html').write_text(page)


if __name__=='__main__':main()
