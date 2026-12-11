import copy
import json
import pickle

import numpy as np
import pytest
import torch

from walk_like_that.config.default import Config
from walk_like_that.data.motion_repr import MotionLayout, pack
from walk_like_that.evaluation.benchmark import digest
from walk_like_that.evaluation.overfit_sanity import prepare, exact_metrics, noise_bank, evaluate, run
from walk_like_that.models.diffusion_model import MotionModel
from walk_like_that.models.gaussian_diffusion import GaussianDiffusion


@pytest.fixture
def fixed_data():
    torch.set_num_threads(2)
    motions=[]
    for style in ('Neutral','Zombie','Aeroplane'):
        root=np.zeros((100,3),dtype=np.float32);root[:,2]=1;root[:,0]=np.arange(100)/60
        q=np.zeros((100,3,4),dtype=np.float32);q[...,0]=1
        motions.append(dict(filename=f'{style}/{style}_FW.bvh',style_name=style,
                            global_root_positions=root,local_joint_rotations=q,
                            offsets=np.array([[0,0,0],[.2,.1,.3],[0,.1,-.9]],dtype=np.float32)))
    data=dict(motions=motions,parent_indices=[-1,0,0],joint_names=['Hips','RightWrist','LeftAnkle'],
              fps=30,holdout_styles=['Aeroplane'])
    c=Config(latent_dim=16,ff_size=32,num_layers=1,dropout=0.,past_mask_prob=0.,
             past_frames=3,future_frames=6,overlap=1,style_min=6,style_max=12,diffusion_steps=2)
    spec=dict(fps=30,past_frames=3,future_frames=6,diffusion_steps=2,horizon=12,window_stride=3,
              segments=[dict(style=s,filename=f'{s}/{s}_FW.bvh',start=20,reference_start=0,reference_length=12)
                        for s in ('Neutral','Zombie')],
              updates=2,checkpoints=[0,1,2],batch_size=4,learning_rate=.0001,dropout=0.,past_mask_prob=0.,
              seed=42,train_noise_seeds=[11],eval_noise_seeds=[101],guidance=[[0.,0.],[2.,-1.]],rollout_correction=[False,True],
              gates={'mse_ratio_max':.2,'joint_error_max_m':.02},checkpoint_epoch=26,checkpoint_step=100)
    return data,c,spec


def test_fixed_windows_cover_target_without_reference_or_style_leakage(fixed_data):
    data,c,spec=fixed_data
    batch,windows,segments,sha=prepare(data,c,spec)
    assert len(windows)==6
    for segment in range(2):
        covered={frame for w in windows if w['segment']==segment for frame in range(w['start']+c.past_frames,w['start']+c.past_frames+c.future_frames)}
        assert covered==set(range(23,35))
    prefixed=copy.deepcopy(data)
    for m in prefixed['motions']:m['filename']='100STYLE/'+m['filename']
    assert prepare(prefixed,c,spec)[3]==sha
    prefixed['motions'][0]['local_joint_rotations'][22,1,0]=.5
    assert prepare(prefixed,c,spec)[3]!=sha
    bad=copy.deepcopy(spec);bad['segments'][0]['reference_start']=22
    with pytest.raises(ValueError,match='disjoint'):prepare(data,c,bad)
    bad=copy.deepcopy(spec);bad['segments'][0].update(style='Aeroplane',filename='Aeroplane/Aeroplane_FW.bvh')
    with pytest.raises(ValueError,match='seen style'):prepare(data,c,bad)
    assert not torch.equal(noise_bank(batch['future'].shape,2,[11]),noise_bank(batch['future'].shape,2,[101]))


def test_exact_joint_metrics_do_not_align_away_world_or_wrist_error():
    layout=MotionLayout(3);names=['Hips','RightWrist','LeftAnkle']
    root=torch.zeros(1,5,3);pos=torch.zeros(1,5,3,3);rot=torch.eye(3).expand(1,5,3,3)
    target=pack(root,rot,rot[:,:,None].expand(-1,-1,2,-1,-1),pos,rot[:,:,None].expand(-1,-1,3,-1,-1))
    translated=pack(root+.3,rot,rot[:,:,None].expand(-1,-1,2,-1,-1),pos+.3,rot[:,:,None].expand(-1,-1,3,-1,-1))
    metrics=exact_metrics(translated,target,layout,names)
    assert metrics['joint_error_m'][0]==pytest.approx(np.sqrt(3)*.3)
    assert metrics['body_joint_error_m'][0]==0
    pos[:,:,1,2]=.2
    wrist=pack(root,rot,rot[:,:,None].expand(-1,-1,2,-1,-1),pos,rot[:,:,None].expand(-1,-1,3,-1,-1))
    metrics=exact_metrics(wrist,target,layout,names)
    assert metrics['joint_RightWrist_error_m'][0]==pytest.approx(.2)
    assert metrics['RightWrist_vertical_signed_m'][0]==pytest.approx(.2)
    assert metrics['RightWrist_forward_mae_m'][0]==0
    assert exact_metrics(target,target,layout,names)['feature_mse']==[0.]


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_paired_jobs_start_equal_evaluation_preserves_rng_and_objective_isolated(fixed_data,tmp_path,device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    data,c,spec=fixed_data
    model=MotionModel(3,c).to(device).train();diffusion=GaussianDiffusion(c.diffusion_steps).to(device)
    batch,windows,segments,sha=prepare(data,c,spec,device)
    rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else []
    a=evaluate(model,diffusion,batch,windows,segments,data,spec,tmp_path/'eval',video=False)
    assert model.training
    torch.testing.assert_close(rng,torch.get_rng_state())
    if device=='cuda':
        for before,after in zip(cuda_rng,torch.cuda.get_rng_state_all()):torch.testing.assert_close(before,after)
    assert a['denoising_predictions']==24 and a['sampled_blocks']==4 and a['rollouts']==8
    checkpoint=tmp_path/'source.pt'
    torch.save(dict(model=model.state_dict(),config=c.to_dict(),parents=data['parent_indices'],joint_names=data['joint_names'],epoch=25,step=100),checkpoint)
    data_path=tmp_path/'data.pkl';data_path.write_bytes(pickle.dumps(data))
    spec.update(selected_data_sha256=sha,checkpoint_sha256=digest(checkpoint),allowed_data_sha256=[digest(data_path)])
    protocol=tmp_path/'protocol.json';protocol.write_text(json.dumps(spec))
    results=[]
    for variant in ('full','reconstruction'):
        result=run(data_path,checkpoint,protocol,tmp_path/variant,variant,device,video=False)
        results.append(json.loads(result.read_text()))
        history=json.loads((tmp_path/variant/'training_history.json').read_text())
        assert len(history)==2
        for row in history:
            assert row['objective']==row['loss' if variant=='full' else 'reconstruction']
        initial=json.loads((tmp_path/variant/'update_00000/report.json').read_text())
        for k,v in a['metrics'].items():assert initial['metrics'][k]==pytest.approx(v,abs=1e-6)
        final=torch.load(tmp_path/variant/'update_00002.pt',map_location='cpu',weights_only=False)
        assert final['diagnostic_only'] and final['diagnostic_updates']==2
        assert not torch.equal(final['model']['output.weight'],model.state_dict()['output.weight'].cpu())
        assert all(int(state['step'])==2 for state in final['optimizer']['state'].values())
        with pytest.raises(ValueError,match='overwrite'):run(data_path,checkpoint,protocol,tmp_path/variant,variant,device,video=False)
    assert results[0]['provenance']['schedule_sha256']==results[1]['provenance']['schedule_sha256']
    full=torch.load(tmp_path/'full/update_00002.pt',map_location='cpu',weights_only=False)
    recon=torch.load(tmp_path/'reconstruction/update_00002.pt',map_location='cpu',weights_only=False)
    assert not torch.equal(full['model']['output.weight'],recon['model']['output.weight'])
