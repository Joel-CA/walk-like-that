import pytest
import torch
from walk_like_that.config import Config
from walk_like_that.models.diffusion_model import MotionModel
from walk_like_that.models.gaussian_diffusion import GaussianDiffusion
from walk_like_that.models.attention import attention_bias
from walk_like_that.evaluation.pose_attention_ablation import pose_attention


def test_only_pose_keys_change_in_every_layer_and_baseline_is_exact():
    torch.manual_seed(51)
    c=Config(latent_dim=16,ff_size=32,num_layers=2,num_heads=2,dropout=0.,past_frames=3,future_frames=6,overlap=1,diffusion_steps=3)
    model=MotionModel(3,c).eval();diffusion=GaussianDiffusion(3)
    past=torch.randn(1,3,model.layout.dim);trajectory=torch.randn(1,6,4);latent=torch.randn(1,16)
    torch.manual_seed(52);plain=diffusion.sample(model,past,trajectory,latent);rng=torch.get_rng_state().clone()
    torch.manual_seed(52)
    with pose_attention(model,-1.) as count:matched=diffusion.sample(model,past,trajectory,latent)
    assert torch.equal(plain,matched) and torch.equal(rng,torch.get_rng_state()) and count['calls']==3
    seen=[]
    def capture(module,args,kwargs):seen.append(kwargs['attn_mask'].clone())
    handles=[layer.self_attn.register_forward_pre_hook(capture,with_kwargs=True) for layer in model.encoder.layers]
    try:
        with pose_attention(model,-1.5):diffusion.sample(model,past,trajectory,latent)
        assert len(seen)==c.num_layers*c.diffusion_steps
        expected=attention_bias(2+2*6+2*3,1,8,14,2.,-1.);expected[:,8:11]=-1.5
        assert all(torch.equal(mask,expected) for mask in seen)
        with pytest.raises(RuntimeError):
            with pose_attention(model,-2.):raise RuntimeError('stop')
        assert not model.encoder._forward_pre_hooks
        with pytest.raises(ValueError,match='Unexpected baseline'):
            with pose_attention(model,-2.):diffusion.sample(model,past,trajectory,latent,past_weight=-2.)
        assert not model.encoder._forward_pre_hooks
    finally:
        for handle in handles:handle.remove()
    torch.manual_seed(52);assert torch.equal(plain,diffusion.sample(model,past,trajectory,latent))
