from types import SimpleNamespace
import math
import numpy as np
import pytest
import torch

from walk_like_that.data.motion_repr import MotionLayout, pack, yaw_matrix, forward_kinematics
from walk_like_that.inference.rollout import rollout


class Model:
    config=SimpleNamespace(past_frames=3,future_frames=6,overlap=1,fps=30)
    layout=MotionLayout(2)

    def eval(self):return self
    def encode_style(self,x):return torch.zeros(1,2)


def features(root, yaw):
    rot=yaw_matrix(yaw)
    joint=torch.eye(3).expand(len(root),1,3,3)
    local=torch.cat((rot[:,None],joint),1)
    pos,rots=forward_kinematics(local,root,torch.tensor([[0.,0.,0.],[0.,0.,-1.]]),[-1,0])
    return pack(root,rot,joint,pos,rots)


class DriftingSampler:
    def sample(self,model,past,trajectory,latent,*weights):
        t=trajectory[0]
        # Exceed the 0.5 m feedback bound so desired and original paths diverge.
        root=torch.cat((t[:,:2]+torch.tensor([.8,0.]),torch.ones(len(t),1)),-1)
        return features(root,torch.atan2(t[:,2],t[:,3]))[None]


def test_saved_conditions_use_call_frames_and_original_path_persists():
    model=Model();sampler=DriftingSampler()
    seed=features(torch.tensor([[4.,-2.,1.]]).repeat(3,1),torch.full((3,),.7))
    commands=torch.tensor([[1.,.2,.3]]).repeat(13,1);commands[8:,2]=-.2
    state={}
    first=rollout(model,sampler,seed,seed,commands[:6],state=state)
    second=rollout(model,sampler,seed,seed,commands[6:],state=state)
    assert int(second['condition_call_start'][0])==6
    x,y,angle=4.,-2.,.7;expected=[]
    for vx,vy,w in commands.tolist():
        x+=(math.cos(angle)*vx-math.sin(angle)*vy)/30
        y+=(math.sin(angle)*vx+math.cos(angle)*vy)/30
        angle+=w/30;expected.append([x,y,angle])
    np.testing.assert_allclose(torch.cat((first['command_trajectory'],second['command_trajectory'])),expected,atol=2e-6)
    for offset,result in [(0,first),(6,second)]:
        starts=result['condition_call_start'].tolist()
        for i,absolute in enumerate(starts):
            start=absolute-offset
            stop=starts[i+1]-offset if i+1<len(starts) else len(result['features'])
            local=result['condition_local'][i,:stop-start]
            ax,ay,theta=result['condition_anchor'][i].tolist()
            xy=local[:,:2].numpy() @ np.array([[math.cos(theta),math.sin(theta)],[-math.sin(theta),math.cos(theta)]])
            xy+=np.array([ax,ay])
            yaw=theta+np.arctan2(local[:,2],local[:,3]).numpy()
            expected=np.column_stack((xy,np.arctan2(np.sin(yaw),np.cos(yaw))))
            np.testing.assert_allclose(result['conditioned'][start:stop],expected,atol=2e-6)
    assert not torch.allclose(second['conditioned'],second['command_trajectory'])
    assert not torch.allclose(second['desired'],second['command_trajectory'])


def test_trajectory_error_rejects_misalignment_and_wraps_yaw():
    from walk_like_that.evaluation.trajectory_error import trajectory_error
    root=np.array([[1.,0.,0.],[1.,0.,0.]])
    desired=np.array([[0.,0.,-np.pi+.01],[0.,0.,-np.pi+.01]])
    result=trajectory_error(root,np.full(2,np.pi-.01),desired)
    assert result['position_error_cm']==100
    assert result['yaw_error_deg']==pytest.approx(np.degrees(.02))
    with pytest.raises(ValueError,match='frame-aligned'):trajectory_error(root,np.zeros(2),desired[:1])
    desired[0,0]=np.nan
    with pytest.raises(ValueError,match='finite'):trajectory_error(root,np.zeros(2),desired)
