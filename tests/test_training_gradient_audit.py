import pytest
import torch
from walk_like_that.config import Config
from walk_like_that.models.diffusion_model import MotionModel
from walk_like_that.data.motion_repr import MotionLayout
from walk_like_that.evaluation.training_gradient_audit import controlled_mode, conditioning


def test_forced_masks_pair_dropout_and_restore_configuration():
    torch.manual_seed(89)
    c=Config(latent_dim=16,ff_size=32,num_layers=2,num_heads=2,dropout=.2,past_frames=3,future_frames=6,overlap=1)
    m=MotionModel(3,c).eval();past=torch.randn(1,3,m.layout.dim)
    args=(torch.randn(1,6,m.layout.dim),torch.tensor([2]),past,torch.randn(1,6,4),torch.randn(1,8,m.layout.dim))
    observations={};drop_patterns=[]
    def pose_hook(module,args):observations['pose']=args[0].detach().clone()
    def dropout_hook(module,args,output):
        # Only nonzero inputs can reveal the dropout decision unambiguously.
        drop_patterns.append((args[0].detach()!=0,output.detach()==0))
    handles=[m.past.register_forward_pre_hook(pose_hook)]
    handles += [d.register_forward_hook(dropout_hook) for d in m.modules() if isinstance(d,torch.nn.Dropout)]
    rng=torch.get_rng_state().clone();patterns=[];ends=[]
    try:
        for masked in (False,True):
            drop_patterns.clear()
            with torch.random.fork_rng(devices=[]),controlled_mode(m,'train',masked):
                torch.manual_seed(701);m(*args);ends.append(torch.get_rng_state().clone())
                assert m.training and c.past_mask_prob==float(masked)
                assert torch.equal(observations['pose'],past*(not masked))
                patterns.append(list(drop_patterns))
            assert not m.training and c.past_mask_prob==.15
        assert torch.equal(ends[0],ends[1]) and torch.equal(rng,torch.get_rng_state())
        assert len(patterns[0])==len(patterns[1])>0
        for (valid_a,zero_a),(valid_b,zero_b) in zip(*patterns):
            valid=valid_a&valid_b
            assert torch.equal(zero_a[valid],zero_b[valid])
        with pytest.raises(RuntimeError):
            with controlled_mode(m,'train',True):raise RuntimeError('interrupted')
        assert not m.training and c.past_mask_prob==.15
    finally:
        for h in handles:h.remove()


def test_rotation_conditioning_detects_parallel_vectors():
    layout=MotionLayout(3);x=torch.zeros(1,2,layout.dim)
    rotations=x[...,3:layout.joint_rot.stop].reshape(1,2,3,6)
    rotations[...,0]=1;rotations[...,4]=1
    assert conditioning(x,layout)['rotation_perpendicular_norm_min']==1
    rotations[0,1,2]=torch.tensor([1.,0.,0.,1.,1e-5,0.])
    r=conditioning(x,layout)
    assert r['rotation_perpendicular_norm_min']<1.1e-5 and (r['worst_frame'],r['worst_joint'])==(1,2)
