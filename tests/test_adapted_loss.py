import copy
import pytest
import torch

from walk_like_that.config import Config
from walk_like_that.data.motion_repr import MotionLayout, pack
from walk_like_that.models.losses import (
    motion_loss, objective_provenance, validate_objective_checkpoint, resolve_foot_indices,
)


def case():
    c=Config(loss_version='camdm_adapted_v1',foot_contact_mode='velocity',foot_joint_names=['Ankle'])
    c.foot_indices=resolve_foot_indices(c,['Root','Ankle'])
    layout=MotionLayout(2);root=torch.zeros(1,5,3,dtype=torch.float64)
    rot=torch.eye(3,dtype=torch.float64).expand(1,5,3,3)
    pos=root[:,:,None].expand(-1,-1,2,-1).clone();pos[:,:,1,2]=.1
    target=pack(root,rot,rot[:,:,None],pos,rot[:,:,None].expand(-1,-1,2,-1,-1))
    offsets=torch.tensor([[[0.,0.,0.],[0.,0.,.1]]],dtype=torch.float64)
    return c,layout,target,offsets


def test_adapted_contact_uses_fk_xyz_and_per_frame_units():
    c,layout,target,offsets=case()
    pred=target.clone();pred[0,:,0]=torch.arange(5,dtype=torch.float64)*.01
    # Explicit positions still equal target: the foot term must see FK sliding.
    pred.requires_grad_()
    r=motion_loss(pred,target,layout,offsets,[-1,0],c)
    assert float(r['foot'])==pytest.approx(.01**2/3)
    assert float(r['fk_velocity'])==pytest.approx(.01**2/3)
    assert float(r['rotation_velocity'])==0 and float(r['geometry'])>0
    grad=torch.autograd.grad(r['foot'],pred)[0]
    torch.testing.assert_close(grad[0,:,0],torch.tensor([-1.,0.,0.,0.,1.],dtype=torch.float64)*(.02/12))
    c.fps=60
    assert float(motion_loss(pred,target,layout,offsets,[-1,0],c)['foot'])==pytest.approx(float(r['foot']))
    vertical=target.clone();vertical[0,:,2]=torch.arange(5,dtype=torch.float64)*.01
    assert float(motion_loss(vertical,target,layout,offsets,[-1,0],c)['foot'])==pytest.approx(.01**2/3)


def test_adapted_contact_reduction_includes_noncontact_frames():
    c,layout,target,offsets=case()
    pred=target.clone();pred[0,:,0]=torch.arange(5,dtype=torch.float64)*.01
    target[0,:,0]=torch.tensor([0.,0.,0.,.02,.04],dtype=torch.float64)
    r=motion_loss(pred,target,layout,offsets,[-1,0],c)
    assert float(r['contact_fraction'])==.5
    assert float(r['foot'])==pytest.approx(.5*.01**2/3)
    target[0,:,0]=torch.arange(5,dtype=torch.float64)*.02
    pred.requires_grad_();r=motion_loss(pred,target,layout,offsets,[-1,0],c)
    assert float(r['contact_fraction'])==float(r['foot'])==0
    assert (torch.autograd.grad(r['foot'],pred)[0]==0).all()


def test_adapted_exact_target_zero_and_objective_provenance():
    c,layout,target,offsets=case()
    assert float(motion_loss(target,target,layout,offsets,[-1,0],c)['loss'])==0
    provenance=objective_provenance(c)
    validate_objective_checkpoint({'objective':provenance},c)
    with pytest.raises(ValueError,match='provenance'):validate_objective_checkpoint({},c)
    bad=copy.deepcopy(provenance);bad['spec']['foot_weight']=999
    with pytest.raises(ValueError,match='provenance'):validate_objective_checkpoint({'objective':bad},c)
    validate_objective_checkpoint({},Config())  # Backward compatibility.
    with pytest.raises(ValueError,match='exactly once'):resolve_foot_indices(c,['Root','DifferentFoot'])
    with pytest.raises(ValueError,match='velocity contact'):Config(loss_version='camdm_adapted_v1')
