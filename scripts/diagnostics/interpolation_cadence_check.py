"""Reproduce the constant-command offline versus live-viewer call schedule."""
import json,pickle
from pathlib import Path
import torch
from walk_like_that.train_diffusion import load_checkpoint
from walk_like_that.demo import motion_features
from walk_like_that.evaluation.style_blend_sweep import select_clip
from walk_like_that.inference.style_interpolation import slerp
from walk_like_that.inference.rollout import rollout

Path('runs/interpolation_protocol_audit_20261110').mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
model,diffusion,saved=load_checkpoint('runs/joint_final_20261109/checkpoints/epoch_0100.pt','cpu')
with open('data/100style.pkl','rb') as f:data=pickle.load(f)
c=model.config;m=select_clip(data,'Neutral','FW');initial=motion_features(m,saved['parents'],start=len(m['global_root_positions'])//2,length=c.past_frames,anchor=c.past_frames-1)
refs=[]
for style in ('Aeroplane','Dinosaur'):
 m=select_clip(data,style,'FW');refs.append(motion_features(m,saved['parents'],start=(len(m['global_root_positions'])-c.style_max)//2,length=c.style_max))
with torch.inference_mode():
 z=slerp(*[model.encode_style(r[None]) for r in refs],.6)
 torch.manual_seed(2026);full=rollout(model,diffusion,initial,refs[0],torch.tensor([.8,0.,0.]).repeat(120,1),latent_schedule=lambda _:z)
 torch.manual_seed(2026);state={};calls=[];parts=[]
 for i in range(12):
  result=rollout(model,diffusion,initial,refs[0],torch.tensor([.8,0.,0.]).repeat(10,1),latent_schedule=lambda _:z,state=state)
  calls+=result['condition_call_start'].tolist();parts.append(result['features'])
 out=dict(offline_call_starts=full['condition_call_start'].tolist(),interactive_call_starts=calls,initial_10_frames_exact=bool(torch.equal(full['features'][:10],parts[0])),scope='Constant command/latent, parent checkpoint, shared starting RNG. Later RNG consumption differs because call counts differ; not an isolated motion-quality comparison.')
Path('runs/interpolation_protocol_audit_20261110/cadence.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
