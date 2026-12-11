import copy
import random
import numpy as np
import pytest
import torch
from walk_like_that.config import Config
from walk_like_that.models.diffusion_model import MotionModel
from walk_like_that.models.gaussian_diffusion import GaussianDiffusion
from walk_like_that.evaluation.benchmark import make_manifest, validate_manifest, evaluate


def test_checkpoint_split_rejects_all100_legacy_holdout(benchmark_data):
    from walk_like_that.evaluation.benchmark import validate_checkpoint_split
    data, _ = benchmark_data
    saved = dict(parents=data['parent_indices'], joint_names=data['joint_names'],
                 holdout_styles=list(reversed(data['holdout_styles'])))
    validate_checkpoint_split(saved, data)
    saved['holdout_styles'] = []
    with pytest.raises(ValueError, match='holdout split differs'):
        validate_checkpoint_split(saved, data)
    validate_checkpoint_split(saved, {**data, 'holdout_styles': []})
    del saved['holdout_styles']
    with pytest.raises(ValueError, match='holdout split differs'):
        validate_checkpoint_split(saved, {**data, 'holdout_styles': []})


@pytest.fixture
def benchmark_data():
    torch.set_num_threads(2)
    motions = []
    for i, style in enumerate(['Neutral', 'Zombie', 'Aeroplane', 'Dinosaur']):
        q = np.zeros((180, 3, 4), dtype=np.float32); q[...,0] = 1
        root = np.zeros((180,3), dtype=np.float32); root[:,2] = 1
        root[:,0] = np.arange(180)/60
        motions.append(dict(filename=f'{style}_FW.bvh', style_name=style, style=i,
                            global_root_positions=root, local_joint_rotations=q,
                            offsets=np.array([[0,0,0],[0,.2,.2],[0,0,-.9]],dtype=np.float32)))
    data = dict(motions=motions, styles=[m['style_name'] for m in motions],
                holdout_styles=['Aeroplane','Dinosaur'], parent_indices=[-1,0,0],
                joint_names=['Hips','Chest','LeftAnkle'], fps=30)
    c = Config(latent_dim=16, ff_size=32, num_layers=1, dropout=0., past_frames=3,
               future_frames=6, overlap=1, style_min=6, style_max=12, diffusion_steps=2)
    return data, c


def test_manifest_is_deterministic_and_disjoint(benchmark_data):
    data, c = benchmark_data
    a = make_manifest(data,c,'sha',windows=2)
    assert a == make_manifest(data,c,'sha',windows=2)
    validate_manifest(data,c,a)
    assert {r['style'] for r in a['windows'] if r['split']=='heldout'} == set(data['holdout_styles'])
    for row in a['windows']:
        other = a['windows'][row['swapped_id']]
        assert other['style'] != row['style'] and other['split'] == row['split']
    bad = copy.deepcopy(a); bad['windows'][0]['reference_start'] = bad['windows'][0]['start']
    with pytest.raises(ValueError,match='overlap'):
        validate_manifest(data,c,bad)


def test_benchmark_is_repeatable_and_preserves_training_state(benchmark_data,tmp_path):
    data,c = benchmark_data
    manifest = make_manifest(data,c,'sha',windows=1,seeds=(101,),seconds=.2)
    manifest['commands'] = {'straight':[.8,0.,0.]}
    model = MotionModel(3,c).train(); diffusion = GaussianDiffusion(2)
    rng = torch.get_rng_state().clone(); np_rng=np.random.get_state(); py_rng=random.getstate()
    a = evaluate(model,diffusion,data,manifest,tmp_path/'a',batch_size=3)
    assert model.training
    torch.testing.assert_close(rng,torch.get_rng_state())
    assert random.getstate()==py_rng
    np.testing.assert_array_equal(np_rng[1],np.random.get_state()[1])
    b = evaluate(model,diffusion,data,manifest,tmp_path/'b',batch_size=3)
    assert a['metrics'] == b['metrics']
    assert a['rollout_count'] == 16
    assert a['denoising_predictions'] == len(manifest['windows'])*2*2*2
    assert all(np.isfinite(list(a['metrics'].values())))
    assert (tmp_path/'a/denoising.json').exists()
    assert 'validation/heldout/weighted_mse' in a['metrics']


def test_trainer_runs_manifest_evaluation(benchmark_data,tmp_path,monkeypatch):
    import json
    import pickle
    from walk_like_that.evaluation.benchmark import digest
    from walk_like_that.train_diffusion import train
    data,c = benchmark_data
    data.update(version=2, train_motions=data['motions'][:2], test_motions=data['motions'][2:])
    c.epochs=2; c.batch_size=2
    path=tmp_path/'data.pkl'
    with path.open('wb') as f:
        pickle.dump(data,f)
    manifest=make_manifest(data,c,digest(path),windows=1,seeds=(101,),seconds=.2)
    manifest['commands']={'straight':[.8,0.,0.]}
    manifest_path=tmp_path/'manifest.json'
    manifest_path.write_text(json.dumps(manifest))
    def render(positions,titles,parents,path,fps,heading_text):
        assert all(len(p)==6 for row in positions for p in row)
        path.write_bytes(b'validation-video')
    monkeypatch.setattr('walk_like_that.evaluation.benchmark.render_comparison',render)
    train(path,tmp_path/'train',c,max_steps=1,preview_every=0,eval_manifest=manifest_path,eval_video=True)
    report=json.loads((tmp_path/'train/evaluation/epoch_0001/report.json').read_text())
    assert report['rollout_count']==16
    assert np.isfinite(report['metrics']['validation/heldout/weighted_mse'])
    assert (tmp_path/'train/evaluation/epoch_0001/rollouts.gif').exists()


def test_selection_requires_paired_improvement_and_rollout_guardrails():
    from walk_like_that.evaluation.select_checkpoint import choose, PRIMARY, GUARDRAILS
    manifest=dict(windows=[1],seeds=[101],diffusion_steps=2,rollouts=[1],commands={'straight':[.8,0,0]})
    def report(score,pose=1.):
        return dict(manifest=manifest,denoising_predictions=8,rollout_count=2,
                    metrics={PRIMARY:score,GUARDRAILS[0]:1.,GUARDRAILS[1]:pose},
                    clip_scores=[dict(split='heldout',style=s,filename=s+str(i),mse=score)
                                 for s in ('A','B') for i in range(3)])
    reports=dict(continuation=report(1.),history_mask_50=report(.8),velocity_contact=report(.7,pose=1.2))
    assert choose(reports)['selected']=='history_mask_50'
    reports['history_mask_50']=report(1.01)
    assert choose(reports)['selected']=='continuation'
    reports['velocity_contact']['rollout_count']=1
    with pytest.raises(ValueError,match='Incomplete'):
        choose(reports)


def test_rollout_only_keeps_baseline_and_propagates_attention_weights(benchmark_data,tmp_path):
    data,c = benchmark_data
    manifest = make_manifest(data,c,'sha',windows=1,seeds=(101,),seconds=.2)
    manifest['commands'] = {'straight':[.8,0.,0.]}
    model = MotionModel(3,c); diffusion = GaussianDiffusion(2)
    full = evaluate(model,diffusion,data,manifest,tmp_path/'full')
    only = evaluate(model,diffusion,data,manifest,tmp_path/'only',rollout_only=True)
    assert only['denoising_predictions']==0 and only['clip_scores']==[]
    assert only['rollouts']==full['rollouts']
    other = evaluate(model,diffusion,data,manifest,tmp_path/'other',rollout_only=True,style_weight=4.,past_weight=-2.)
    assert other['rollouts']!=only['rollouts']
    assert other['style_weight']==4. and other['past_weight']==-2.


def test_native_commands_reconstruct_turning_trajectory_across_yaw_wrap():
    from walk_like_that.data.motion_repr import MotionLayout,pack,yaw_matrix
    from walk_like_that.inference.rollout import command_trajectory
    from walk_like_that.evaluation.reference_diagnostics import native_commands
    commands = torch.tensor([.8,.1,6.]).repeat(40,1)
    expected = command_trajectory(commands,30)
    root = torch.zeros(43,3); root[3:,:2] = expected[:,:2]; root[:,2] = 1.
    yaw = torch.zeros(43); yaw[3:] = torch.atan2(expected[:,2],expected[:,3])
    rot = yaw_matrix(yaw)
    features = pack(root,rot,torch.eye(3).expand(43,2,3,3),root[:,None].expand(-1,3,-1),rot[:,None].expand(-1,3,-1,-1))
    recovered = native_commands(features,MotionLayout(3),3,30)
    torch.testing.assert_close(recovered,commands,atol=3e-5,rtol=3e-5)
    torch.testing.assert_close(command_trajectory(recovered,30),expected,atol=2e-6,rtol=2e-5)


def test_reference_diagnostics_pair_clips_and_randomness(benchmark_data,tmp_path):
    from walk_like_that.evaluation.reference_diagnostics import evaluate_references,make_cases
    data,c = benchmark_data
    extra = copy.deepcopy(data['motions'])
    for m in extra: m['filename']=m['filename'].replace('_FW','_BW')
    data['motions'] += extra
    manifest = make_manifest(data,c,'sha',windows=1,seeds=(101,),seconds=.2)
    manifest['rollouts']=manifest['rollouts'][::2]
    cases = make_cases(data,c,manifest)
    for case in cases:
        if case['condition']=='same_clip':
            a,b=case['reference_start'],case['content_start']
            assert a+case['reference_length']<=b or a>=b+c.past_frames+6
        if case['condition']=='cross_clip':
            assert case['reference_filename']!=case['filename']
            assert case['reference_style']==case['style']
        if case['condition']=='wrong_style': assert case['reference_style']!=case['style']
    model = MotionModel(3,c).train(); diffusion = GaussianDiffusion(2)
    rng = torch.get_rng_state().clone()
    report = evaluate_references(model,diffusion,data,manifest,tmp_path,video=False)
    assert model.training
    torch.testing.assert_close(rng,torch.get_rng_state())
    assert report['rollout_count']==len(cases)*4
    assert len(report['records'])==len(cases)*12
    assert all(np.isfinite(list(report['metrics'].values())))
    for row in report['records']:
        assert ('native_target_feature_mse' in row)==(row['command']=='native')
    # A full block and the first autoregressive segment share initial and
    # posterior noise. Subsequent rollout segments depend on generated history.
    arrays=np.load(tmp_path/'case0_native_matched_seed101.npz')
    # Native commands can vary every frame, triggering the F/2 early update.
    stride=c.future_frames//2
    np.testing.assert_allclose(arrays['positions'][:stride],arrays['single_block'][:stride],atol=2e-6)


def test_attention_selection_rejects_contact_loss_and_incomplete_grid():
    from walk_like_that.evaluation.inference_sweep import SETTINGS,setting_name,select_setting
    manifest=dict(rollouts=[1],seeds=[101],commands={'straight':[.8,0,0]},holdout_styles=['A','B'])
    prefix='rollout_eval/heldout/common/'
    def report(pose=1.,contact=.5):
        return dict(manifest=manifest,rollout_count=2,metrics={prefix+k:v for k,v in
                    dict(pose_mean_error_m=pose,position_drift_m=1.,yaw_error_rad=1.,
                         ankle_sliding_proxy_mps=1.,bone_length_error_m=1.,ankle_contact_fraction=contact).items()},
                    rollouts=[dict(style=s,filename=s,history='common',pose_mean_error_m=pose) for s in ('A','B')])
    reports={setting_name(s,p):report() for s,p in SETTINGS}
    candidate=setting_name(4.,-2.)
    reports[candidate]=report(.8,.1)
    assert not select_setting(reports)['qualified']
    reports[candidate]=report(.8,.49)
    assert select_setting(reports)['selected']==candidate
    del reports[candidate]
    with pytest.raises(ValueError,match='Incomplete'):
        select_setting(reports)


def test_reference_action_controls_and_turning_are_complete(benchmark_data,tmp_path):
    from walk_like_that.evaluation.reference_diagnostics import evaluate_references,make_cases
    data,c = benchmark_data
    originals = list(data['motions'])
    for action in ('BW','SW'):
        for motion in originals:
            extra = copy.deepcopy(motion)
            extra['filename'] = extra['filename'].replace('_FW', '_'+action)
            data['motions'].append(extra)
    manifest = make_manifest(data,c,'sha',windows=1,seeds=(101,),seconds=.2)
    manifest['rollouts'] = manifest['rollouts'][::2]
    manifest['diagnostic_reference_actions'] = ['BW','SW']
    manifest['diagnostic_commands'] = ['native','straight','turn']
    cases = make_cases(data,c,manifest)
    assert len(cases) == 44
    for action in ('BW','SW'):
        selected = [r for r in cases if r['condition']=='cross_clip_'+action]
        assert len(selected)==4
        assert all(r['reference_action']==action and r['reference_length']==c.style_max
                   and r['filename']!=r['reference_filename'] and r['style']==r['reference_style'] for r in selected)
    report = evaluate_references(MotionModel(3,c),GaussianDiffusion(2),data,manifest,tmp_path,video=False)
    assert report['rollout_count'] == 264
    assert len(report['records']) == 792
    assert {r['command'] for r in report['records']} == {'native','straight','turn'}
    assert all('pose_upper_mean_error_m' in r and 'pose_lower_mean_error_m' in r for r in report['records'])
    data['motions'] = [m for m in data['motions'] if '_SW' not in m['filename']]
    with pytest.raises(ValueError,match='Missing cross-clip SW'):
        make_cases(data,c,manifest)


def test_pose_breakdown_isolates_arm_error_in_body_frame():
    from walk_like_that.data.motion_repr import MotionLayout,pack,transform_motion
    from walk_like_that.evaluation.kinematic_metrics import pose_breakdown_metrics
    layout=MotionLayout(4);names=['Hips','Chest','RightWrist','RightAnkle']
    root=torch.zeros(5,3);positions=torch.zeros(5,4,3)
    def features(pos):
        return pack(root,torch.eye(3).expand(5,3,3),torch.eye(3).expand(5,3,3,3),
                    pos,torch.eye(3).expand(5,4,3,3))
    reference=features(positions)
    positions[:,2,0]=.3
    generated=features(positions)
    metrics=pose_breakdown_metrics(generated,reference,layout,names)
    assert metrics['pose_lower_mean_error_m']==0
    assert metrics['pose_arms_mean_error_m']==pytest.approx(.3/np.sqrt(3))
    assert metrics['joint_RightWrist_forward_mean_delta_m']==pytest.approx(.3)
    origin=torch.tensor([2.,3.,0.]);yaw=torch.tensor(.7)
    transformed=pose_breakdown_metrics(transform_motion(generated,layout,origin,yaw),
                                      transform_motion(reference,layout,origin,yaw),layout,names)
    for key,value in metrics.items():
        assert transformed[key]==pytest.approx(value,abs=2e-7)
