import copy
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from walk_like_that.config import Config
from walk_like_that.data.dataset import MotionDataset
from walk_like_that.data.reproduction_protocol import make_manifest, validate_manifest, content_identity, json_hash
from walk_like_that.evaluation.benchmark import digest
from walk_like_that.evaluation.classifier_validation import make_manifest as classifier_manifest, manifest_hash, validate_acceptance
from walk_like_that.evaluation.reproduction_schedule import make_schedule, cases, commands, transition_result


@pytest.fixture
def protocol_data(tmp_path):
    styles=['Aeroplane','Dinosaur','Neutral']+[f'Style{i:03d}' for i in range(97)]
    motions=[]
    for label,style in enumerate(styles):
        for clip in range(3):
            q=np.zeros((200,2,4),dtype=np.float32);q[...,0]=1
            root=np.zeros((200,3),dtype=np.float32);root[:,2]=1;root[:,0]=np.arange(200)*.01
            motions.append(dict(filename=f'{style}/{clip}.bvh',style=label,style_name=style,
                global_root_positions=root,local_joint_rotations=q,
                offsets=np.array([[0.,0.,0.],[0.,0.,-.9]],dtype=np.float32)))
    data=dict(version=2,motions=motions,styles=styles,fps=30,parent_indices=[-1,0],joint_names=['Root','Ankle'],
              holdout_styles=['Aeroplane','Dinosaur'],train_motions=motions,test_motions=[])
    path=tmp_path/'data.pkl'
    with path.open('wb') as f:pickle.dump(data,f)
    c=Config(loss_version='camdm_adapted_v1',foot_contact_mode='velocity',foot_joint_names=['Ankle'],
             latent_dim=16,ff_size=32,num_layers=1,diffusion_steps=2,epochs=1,batch_size=32)
    cm=classifier_manifest(data,digest(path))
    return data,path,c,cm


def test_diffusion_partitions_budget_content_and_legacy_override(protocol_data):
    data,path,c,cm=protocol_data
    m=make_manifest(data,cm,c,digest(path),'unseen90_10')
    assert {s:len(r) for s,r in m['splits'].items()}==dict(train=90,development=90,test=100)
    assert not set(m['holdout_styles']) & {'Aeroplane','Dinosaur'}
    ds=MotionDataset(path,c,manifest=m)
    assert len(ds)==m['sampling']['training_windows']==90*35
    assert m['sampling']['updates_per_epoch']==99
    assert not set(m['holdout_styles']) & {v['style_name'] for v in ds.motions}
    assert 'Aeroplane' in {v['style_name'] for v in ds.motions}
    duplicate=copy.deepcopy(m);duplicate['splits']['development'][0]=duplicate['splits']['train'][0]
    with pytest.raises(ValueError,match='leakage'):validate_manifest(data,c,duplicate)
    bad=copy.deepcopy(m);bad['sampling']['total_updates']+=1
    with pytest.raises(ValueError,match='budget'):validate_manifest(data,c,bad)
    moved=copy.deepcopy(data)
    for motion in moved['motions']:motion['filename']='/new/prefix/'+motion['filename']
    assert content_identity(moved)==content_identity(data)
    moved['motions'][0]['global_root_positions'][0,0]+=.1
    with pytest.raises(ValueError,match='content'):validate_manifest(moved,c,m)


def test_manifest_training_validation_and_resume_guards(protocol_data,tmp_path):
    from walk_like_that.train_diffusion import train
    data,path,c,cm=protocol_data
    m=make_manifest(data,cm,c,digest(path),'unseen90_10')
    mp=tmp_path/'protocol.json';mp.write_text(json.dumps(m))
    cp=train(path,tmp_path/'train',c,data_manifest=mp,max_steps=1,preview_every=0)
    saved=torch.load(cp,weights_only=False)
    assert saved['data_protocol_sha256']==json_hash(m) and saved['diagnostic_only']
    report=json.loads((tmp_path/'train/development/epoch_0001.json').read_text())
    assert len(report['per_style'])==90
    assert not {r['style'] for r in report['per_style']} & set(m['holdout_styles'])
    with pytest.raises(ValueError,match='diagnostic-only'):
        train(path,tmp_path/'resume',c,data_manifest=mp,resume=cp,preview_every=0)
    with pytest.raises(ValueError,match='data protocol'):
        train(path,tmp_path/'changed',c,resume=cp,preview_every=0)


def test_frozen_acceptance_schedule_and_transition_generation(protocol_data,tmp_path):
    from walk_like_that.evaluation.style_accuracy import StyleClassifier
    from walk_like_that.models.diffusion_model import MotionModel
    from walk_like_that.models.losses import objective_provenance
    from walk_like_that.evaluation.reproduction_generate import run,summarize_transitions
    data,path,c,cm=protocol_data
    dm=make_manifest(data,cm,c,digest(path),'all100')
    model=MotionModel(2,c)
    classifier=StyleClassifier(model.layout.dim,100)
    cp=tmp_path/'classifier.pt'
    saved=dict(model=classifier.state_dict(),feature_dim=model.layout.dim,styles=data['styles'],epoch=1,
               test={'macro_accuracy':.5},classifier_protocol={'manifest':cm,'manifest_sha256':manifest_hash(cm)})
    torch.save(saved,cp)
    receipt=dict(status='frozen_with_limitations',checkpoint_sha256=digest(cp),classifier_manifest_sha256=manifest_hash(cm),
        selected_epoch=1,test_macro_accuracy=.5,dataset_identity=content_identity(data),dataset_sha256_allowlist=[digest(path)])
    validate_acceptance(saved,cp,path,data,receipt)
    bad=copy.deepcopy(receipt);bad['dataset_sha256_allowlist']=[]
    with pytest.raises(ValueError,match='dataset identity'):validate_acceptance(saved,cp,path,data,bad)
    schedule=make_schedule(dm,receipt)
    assert len(list(cases(schedule,'single')))==100 and len(list(cases(schedule,'transition')))==49500
    case=list(cases(schedule,'single'))[0];arr=commands(schedule,case)
    assert arr.shape==(36000,3);np.testing.assert_array_equal(arr,commands(schedule,case))
    assert np.all(arr[:,0]>=0) and np.all(arr[:,0]<=1.2)
    assert transition_result([0,0,1],1,150,30)['first_success_seconds']==pytest.approx(.8)
    assert transition_result([0,0,0],1,150,30)['success'] is False
    checkpoint=tmp_path/'final.pt'
    torch.save(dict(model=model.state_dict(),config=c.to_dict(),parents=data['parent_indices'],
        joint_names=data['joint_names'],offsets=data['motions'][0]['offsets'],epoch=0,
        data_protocol_sha256=json_hash(dm),objective=objective_provenance(c)),checkpoint)
    paths={}
    for name,value in [('manifest',dm),('schedule',schedule),('receipt',receipt)]:
        paths[name]=tmp_path/(name+'.json');paths[name].write_text(json.dumps(value))
    run(checkpoint,path,paths['manifest'],paths['schedule'],cp,paths['receipt'],tmp_path/'generated','transition',0,1)
    files=list((tmp_path/'generated/transition').glob('*.npz'));assert len(files)==1
    with np.load(files[0]) as out:
        assert 150 in out['condition_call_start']
        assert len(out['features'])==300
        assert np.all(out['style_labels'][:150]==0) and np.all(out['style_labels'][150:]==1)
    report=summarize_transitions(tmp_path/'generated/transition',paths['schedule'])
    assert report['cases_observed']==1 and report['cases_required']==49500
    assert not report['complete'] and report['success_rate'] is None
