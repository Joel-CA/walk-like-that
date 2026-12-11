import copy
import numpy as np
import pytest
import torch

from walk_like_that.config.default import Config
from walk_like_that.models.diffusion_model import MotionModel
from walk_like_that.models.gaussian_diffusion import GaussianDiffusion
from walk_like_that.evaluation.inference_transfer import probe_blocks, validate_probes, select_transfer_setting, SETTINGS
from walk_like_that.evaluation.inference_sweep import select_setting, setting_name


def fixture():
    torch.set_num_threads(2)
    motions=[]
    for style in ('Neutral','Zombie'):
        for action in ('FW','BW'):
            root=np.zeros((120,3),dtype=np.float32);root[:,0]=np.arange(120)/60;root[:,2]=1
            q=np.zeros((120,3,4),dtype=np.float32);q[...,0]=1
            if style=='Zombie':q[:,1,0]=np.cos(.3);q[:,1,2]=np.sin(.3)
            motions.append(dict(filename=f'{style}/{style}_{action}.bvh',style_name=style,
                        global_root_positions=root,local_joint_rotations=q,
                        offsets=np.array([[0,0,0],[.2,0,.3],[0,0,-.9]],dtype=np.float32)))
    data=dict(motions=motions,fps=30,parent_indices=[-1,0,1],joint_names=['Hips','RightWrist','RightAnkle'],holdout_styles=[])
    c=Config(latent_dim=16,ff_size=32,num_layers=1,dropout=0.,past_frames=3,future_frames=6,overlap=1,style_min=6,style_max=12,diffusion_steps=2)
    spec=dict(fps=30,past_frames=3,future_frames=6,diffusion_steps=2,seeds=[101],memorized_horizon=12,
        memorized_segments=[dict(style=s,filename=f'{s}/{s}_FW.bvh',start=40,reference_start=20,reference_length=12) for s in ('Neutral','Zombie')],
        common_history={'filename':'Neutral/Neutral_FW.bvh','start':100},cases=[],video_case_ids=[])
    for i,s in enumerate(('Neutral','Zombie')):
        other=('Neutral','Zombie')[1-i]
        for group,action,start in [('memorized','FW',40),('new_same_clip','FW',70),('new_action','BW',70)]:
            spec['cases'].append(dict(id=len(spec['cases']),group=group,style=s,filename=f'{s}/{s}_{action}.bvh',start=start,
                reference={'filename':f'{s}/{s}_FW.bvh','start':20,'length':12},wrong_reference={'filename':f'{other}/{other}_FW.bvh','start':20,'length':12}))
    return data,c,spec


def test_probe_split_excludes_tiny_training_and_reference_windows():
    data,c,spec=fixture();validate_probes(data,c,spec)
    bad=copy.deepcopy(spec);bad['cases'][1]['start']=25
    with pytest.raises(ValueError,match='overlaps memorized'):validate_probes(data,c,bad)
    bad=copy.deepcopy(spec);bad['cases'][0]['start']=75
    with pytest.raises(ValueError,match='not memorized'):validate_probes(data,c,bad)
    bad=copy.deepcopy(spec);bad['cases'][0]['wrong_reference']=bad['cases'][0]['reference']
    with pytest.raises(ValueError,match='style mismatch'):validate_probes(data,c,bad)


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_probe_pairing_exact_scores_and_rng_preservation(tmp_path,device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    data,c,spec=fixture();model=MotionModel(3,c).to(device).train();diffusion=GaussianDiffusion(2).to(device)
    before=torch.get_rng_state().clone();cuda=torch.cuda.get_rng_state_all() if device=='cuda' else []
    a=probe_blocks(model,diffusion,data,spec,tmp_path/'a',0.,0.,video=False)
    assert model.training;torch.testing.assert_close(before,torch.get_rng_state())
    if device=='cuda':
        for x,y in zip(cuda,torch.cuda.get_rng_state_all()):torch.testing.assert_close(x,y)
    b=probe_blocks(model,diffusion,data,spec,tmp_path/'b',0.,0.,video=False)
    assert a['records']==b['records'] and a['reference_swaps']==b['reference_swaps']
    assert a['predictions']==24 and len(a['reference_swaps'])==12
    for row in a['records']:
        assert ('exact_joint_error_m' in row['metrics'])==(row['history']=='matched' and row['reference_condition']=='matched')
    assert any(r['position_change_m']>0 for r in a['reference_swaps'])
    biased=probe_blocks(model,diffusion,data,spec,tmp_path/'biased',2.,-1.,video=False)
    assert biased['metrics']!=a['metrics']


def test_four_setting_selection_preserves_original_gates():
    manifest={'rollouts':[1],'seeds':[101],'commands':{'straight':[1,0,0]},'holdout_styles':['A','B']}
    prefix='rollout_eval/heldout/common/'
    def report(pose):
        return dict(manifest=manifest,rollout_count=2,metrics={prefix+k:v for k,v in dict(pose_mean_error_m=pose,position_drift_m=1.,yaw_error_rad=1.,ankle_sliding_proxy_mps=1.,bone_length_error_m=1.,ankle_contact_fraction=.5).items()},rollouts=[dict(style=s,filename=s,history='common',pose_mean_error_m=pose) for s in ('A','B')])
    reports={setting_name(*s):report(1.) for s in SETTINGS}
    reports[setting_name(0,0)]=report(.84)
    assert select_setting(reports,SETTINGS)['selected']==setting_name(0,0)
    reports[setting_name(0,0)]=report(.9)
    assert not select_setting(reports,SETTINGS)['qualified']
    with pytest.raises(ValueError,match='Incomplete'):select_setting(reports)


def test_transfer_selection_rejects_seen_style_regression():
    manifest={'rollouts':[1],'seeds':[101],'commands':{'straight':[1,0,0]},'holdout_styles':['A','B']}
    prefix='rollout_eval/heldout/common/'
    def report(pose):
        metrics=dict(pose_mean_error_m=pose,position_drift_m=1.,yaw_error_rad=1.,ankle_sliding_proxy_mps=1.,bone_length_error_m=1.,ankle_contact_fraction=.5)
        return dict(manifest=manifest,rollout_count=2,metrics={prefix+k:v for k,v in metrics.items()},
                    rollouts=[dict(style=s,filename=s,history='common',**metrics) for s in ('A','B','Neutral','Zombie')])
    reports={setting_name(*s):report(1.) for s in SETTINGS}
    candidate=setting_name(0,0);reports[candidate]=report(.8)
    assert select_transfer_setting(reports)['selected']==candidate
    reports[candidate]['rollouts'][-1]['yaw_error_rad']=1.11
    result=select_transfer_setting(reports)
    assert result['comparisons'][candidate]['eligible']
    assert not result['comparisons'][candidate]['transfer_eligible']
    assert not result['qualified'] and result['selected']==setting_name(2,-1)
