import pytest
import torch
from walk_like_that.config import Config
from walk_like_that.models.diffusion_model import MotionModel
from walk_like_that.data.motion_repr import motion_differences
from walk_like_that.evaluation.style_history_components import independent_differences, effects


def test_hook_replaces_only_difference_input_and_cleans_up():
    torch.manual_seed(29)
    c=Config(latent_dim=16,ff_size=32,num_layers=1,num_heads=2,dropout=0.,past_frames=3,future_frames=6,overlap=1,diffusion_steps=3)
    model=MotionModel(3,c).eval();model.scale.fill_(2.)
    pose=torch.randn(1,3,model.layout.dim);donor=torch.randn_like(pose)
    seen={}
    handles=[model.past.register_forward_hook(lambda m,a,o:seen.update(pose=a[0].clone())),
             model.difference.register_forward_hook(lambda m,a,o:seen.update(delta=a[0].clone()))]
    args=(torch.randn(1,6,model.layout.dim),torch.tensor([2]),pose,torch.randn(1,6,4))
    latent=torch.randn(1,16)
    with torch.inference_mode():
        expected=model(*args,latent=latent)
        with independent_differences(model,pose,pose):
            assert torch.equal(expected,model(*args,latent=latent))
        with independent_differences(model,pose,donor) as counts:
            model(*args,latent=latent)
            assert counts==dict(pose=1,difference=1)
        torch.testing.assert_close(seen['pose'],pose/2)
        torch.testing.assert_close(seen['delta'],motion_differences(donor,model.layout)/2)
        with pytest.raises(RuntimeError):
            with independent_differences(model,pose,donor):raise RuntimeError('interrupted')
        assert not model.past._forward_pre_hooks and not model.difference._forward_pre_hooks
        assert torch.equal(expected,model(*args,latent=latent))
    for h in handles:h.remove()
    model.train()
    with pytest.raises(ValueError):
        with independent_differences(model,pose,donor):pass


def test_factorial_effects_preserve_interaction_and_total():
    r=effects(dict(AA=10.,BA=7.,AB=9.,BB=2.))
    assert r['pose_average']==-5 and r['difference_average']==-3
    assert r['interaction']==-4 and r['total']==-8
