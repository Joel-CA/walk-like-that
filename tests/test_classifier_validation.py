import copy
import json
import pickle
import numpy as np
import pytest
import torch

from walk_like_that.evaluation.benchmark import digest
from walk_like_that.evaluation.classifier_validation import (
    make_manifest, validate_manifest, ClassifierWindows, train_validated, manifest_hash,
)


def data():
    motions=[]
    for label,style in enumerate(['A','B']):
        for clip in range(3):
            q=np.zeros((32,2,4),dtype=np.float32);q[...,0]=1
            root=np.zeros((32,3),dtype=np.float32);root[:,0]=np.arange(32)*.01;root[:,2]=1
            motions.append(dict(filename=f'{style}/{clip}.bvh',style=label,style_name=style,
                global_root_positions=root,local_joint_rotations=q,
                offsets=np.array([[0.,0.,0.],[0.,label*.2,-.9]],dtype=np.float32)))
    return dict(motions=motions,styles=['A','B'],fps=30,parent_indices=[-1,0],joint_names=['Root','Ankle'],holdout_styles=['B'])


def test_classifier_clips_disjoint_deterministic_and_complete():
    d=data();m=make_manifest(d,'sha')
    assert m==make_manifest(d,'sha')
    assert all(len(rows)==2 for rows in m['splits'].values())
    names=[r['filename'] for rows in m['splits'].values() for r in rows]
    assert len(names)==len(set(names))==6
    assert len(ClassifierWindows(d,m,'train'))==8
    bad=copy.deepcopy(m);bad['splits']['validation'][0]=bad['splits']['train'][0]
    with pytest.raises(ValueError,match='leakage'):validate_manifest(d,bad)
    bad=copy.deepcopy(m);bad['splits']['train'][0]['stop']-=1
    with pytest.raises(ValueError,match='complete'):validate_manifest(d,bad)
    bad=copy.deepcopy(m);bad['splits']['test']=bad['splits']['test'][:1]
    with pytest.raises(ValueError,match='Every style'):validate_manifest(d,bad)


def test_validated_classifier_selects_on_validation_records_separate_test(tmp_path):
    torch.set_num_threads(2)
    d=data();path=tmp_path/'data.pkl'
    with path.open('wb') as f:pickle.dump(d,f)
    m=make_manifest(d,digest(path));mp=tmp_path/'manifest.json';mp.write_text(json.dumps(m))
    checkpoint=tmp_path/'classifier.pt'
    model=train_validated(path,mp,checkpoint,2,'cpu',None,cache_windows=True)
    saved=torch.load(checkpoint,weights_only=False)
    report=json.loads(checkpoint.with_suffix('.validation.json').read_text())
    best=max(report['history'],key=lambda r:r['validation']['macro_accuracy'])['epoch']
    assert saved['epoch']==report['selected_epoch']==best
    assert saved['classifier_protocol']['manifest_sha256']==manifest_hash(m)
    assert saved['validation']['windows']==saved['test']['windows']==8
    assert set(saved['test']['per_style'])=={'A','B'}
    assert report['checkpoint_sha256']==digest(checkpoint)
    with pytest.raises(ValueError,match='overwrite'):train_validated(path,mp,checkpoint,1,'cpu',None)
    m['data_sha256']='bad';mp.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='checksum'):train_validated(path,mp,tmp_path/'bad.pt',1,'cpu',None)


def test_candidate_sanity_runs_fresh_and_marks_checkpoint_diagnostic(tmp_path):
    from walk_like_that.config import Config
    from walk_like_that.evaluation.reproduction_sanity import run
    from walk_like_that.train_diffusion import load_checkpoint
    import yaml
    d=data();d['train_motions']=d['motions'];d['holdout_styles']=[]
    for m in d['motions']:m['global_root_positions'][:,0]=0
    path=tmp_path/'data.pkl'
    with path.open('wb') as f:pickle.dump(d,f)
    rows=[dict(filename=m['filename'],style=m['style_name'],start=12,reference_start=0,reference_length=6)
          for m in (d['motions'][0],d['motions'][3])]
    audit=tmp_path/'audit.json';audit.write_text(json.dumps(dict(data_sha256=digest(path),training_examples=rows)))
    c=Config(loss_version='camdm_adapted_v1',foot_contact_mode='velocity',foot_joint_names=['Ankle'],
             latent_dim=16,ff_size=32,num_layers=1,past_frames=3,future_frames=6,overlap=1,
             style_min=6,style_max=12,diffusion_steps=2)
    cp=tmp_path/'config.yaml';cp.write_text(yaml.safe_dump(c.to_dict()))
    output=tmp_path/'sanity'
    result=run(path,audit,cp,output,updates=2)
    assert result['updates']==2 and result['status']=='complete' and result['contact_fraction']==1
    _,_,saved=load_checkpoint(output/'diagnostic.pt')
    assert saved['diagnostic_only'] and saved['diagnostic_updates']==2
    assert saved['objective']['spec']['version']=='camdm_adapted_v1'
