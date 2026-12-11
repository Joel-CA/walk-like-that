import pytest
import torch
from walk_like_that.config import Config
from walk_like_that.models.diffusion_model import MotionModel
from walk_like_that.models.gaussian_diffusion import GaussianDiffusion
from walk_like_that.data.motion_repr import pack
from walk_like_that.inference.rollout import rollout
from walk_like_that.inference.streaming import StreamingRollout
from walk_like_that.evaluation.style_history_replay import RecordingDiffusion


def setup():
    torch.set_num_threads(2);torch.manual_seed(11)
    c=Config(latent_dim=16,ff_size=32,num_layers=1,num_heads=2,dropout=0.,past_frames=3,future_frames=6,overlap=2,diffusion_steps=3)
    model=MotionModel(3,c).eval();diffusion=GaussianDiffusion(3)
    roots=torch.tensor([[1.,2.,1.],[1.1,2.,1.],[1.2,2.,1.]])
    r=torch.eye(3).repeat(3,1,1)
    seed=pack(roots,r,r[:,None].repeat(1,2,1,1),roots[:,None].repeat(1,3,1),r[:,None].repeat(1,3,1,1))
    latent=torch.nn.functional.normalize(torch.ones(1,16),dim=-1)
    return model,diffusion,seed,latent


def test_constant_stream_matches_offline_features_rng_and_committed_state():
    m,d,seed,z=setup();cmd=torch.tensor([.8,.1,.2]);state={}
    torch.manual_seed(9);expected=rollout(m,d,seed,seed,cmd.repeat(12,1),latent_schedule=lambda _:z,state=state)
    rng=torch.get_rng_state().clone()
    stream=StreamingRollout(m,d,seed);torch.manual_seed(9)
    actual=torch.stack([stream.step(cmd,z) for _ in range(12)])
    assert torch.equal(actual,expected['features'])
    assert torch.equal(rng,torch.get_rng_state())
    assert stream.call_starts==expected['condition_call_start'].tolist()==[0,4,8]
    for k in ('world','pending','unbounded_position','unbounded_yaw'):assert torch.equal(stream.state[k],state[k])
    assert torch.equal(stream.state['controller'].position,state['controller'].position)


@pytest.mark.parametrize('change_at,expected',[ (1,[0,3,7]),(3,[0,3,7]),(4,[0,4]) ])
def test_command_change_uses_displayed_history_and_preserves_overlap(change_at,expected):
    m,d,seed,z=setup();recorder=RecordingDiffusion(d);stream=StreamingRollout(m,recorder,seed)
    frames=[];cmd=torch.tensor([.8,0.,0.])
    for i in range(8):
        if i==change_at:cmd=torch.tensor([.3,.1,.2])
        before=stream.state['world'].clone();pending=stream.state['pending'].clone()
        frame=stream.step(cmd,z);frames.append(frame)
        assert stream.state['frame_offset']==i+1
        assert torch.equal(stream.state['world'],torch.cat((seed,torch.stack(frames)))[-3:])
        if stream.generated_this_step and i:
            from walk_like_that.data.motion_repr import heading,transform_motion
            from walk_like_that.inference.rollout import blend
            yaw=heading(m.layout.split(before[-1])[1]);origin=before[-1,:3].clone();origin[2]=0
            assert torch.equal(recorder.calls[-1]['history'][0],transform_motion(before,m.layout,origin,yaw,inverse=True))
            raw=transform_motion(recorder.calls[-1]['prediction'][0],m.layout,origin,yaw)
            assert torch.equal(frame,blend(pending,raw,m.layout)[0])
    assert stream.call_starts==expected


def test_style_only_changes_wait_for_nominal_call_and_reset_clears_prediction():
    m,d,seed,z=setup();stream=StreamingRollout(m,d,seed);cmd=torch.tensor([.8,0.,0.])
    for i in range(5):
        stream.step(cmd,z if i==0 else -z,tag='A' if i==0 else 'B')
        assert stream.active_tag==('A' if i<4 else 'B')
    assert stream.call_starts==[0,4]
    stream.reset();assert stream.state['frame_offset']==0 and stream.prediction is None
    assert torch.equal(stream.state['world'],seed)
    stream.step(cmd,z,tag='reset');assert stream.call_starts==[0] and stream.active_tag=='reset'


def test_command_reverted_before_minimum_interval_does_not_trigger():
    m,d,seed,z=setup();stream=StreamingRollout(m,d,seed)
    for i in range(5):stream.step(torch.tensor([.2 if i==1 else .8,0.,0.]),z)
    assert stream.call_starts==[0,4]
