import torch
from walk_like_that.config import Config
from walk_like_that.models.diffusion_model import MotionModel
from walk_like_that.data.motion_repr import motion_differences
from walk_like_that.evaluation.conditioning_audit import verify_masking, weights


def test_mask_probability_boundary_and_shared_paths(monkeypatch):
    c=Config(latent_dim=16,ff_size=32,num_layers=1,num_heads=2,dropout=0.,past_frames=3,future_frames=6,overlap=1)
    m=MotionModel(3,c).train();m.scale.fill_(2.)
    h=torch.randn(4,3,m.layout.dim);seen={}
    def capture(name):
        def hook(module,args):seen[name]=args[0].clone()
        return hook
    handles=[m.past.register_forward_pre_hook(capture('pose')),m.difference.register_forward_pre_hook(capture('delta'))]
    def draws(*args,**kwargs):return torch.tensor([.0,.149,.15,.99]).reshape(4,1,1)
    monkeypatch.setattr(torch,'rand',draws)
    args=(torch.randn(4,6,m.layout.dim),torch.zeros(4,dtype=torch.long),h,torch.randn(4,6,4))
    try:
        with torch.no_grad():m(*args,latent=torch.randn(4,16))
        keep=torch.tensor([0,0,1,1])[:,None,None]
        assert torch.equal(seen['pose'],h/2*keep)
        assert torch.equal(seen['delta'],motion_differences(h,m.layout)/2*keep)
        m.eval()
        with torch.no_grad():m(*args,latent=torch.randn(4,16),mask_past=True)
        assert seen['pose'].count_nonzero()==0 and seen['delta'].count_nonzero()==0
    finally:
        for handle in handles:handle.remove()


def test_training_mask_audit_restores_rng_mode_and_hooks():
    c=Config(latent_dim=16,ff_size=32,num_layers=1,num_heads=2,past_frames=3,future_frames=6,overlap=1)
    m=MotionModel(3,c).eval();past=torch.randn(1,3,m.layout.dim);rng=torch.get_rng_state().clone()
    r=verify_masking(m,past,samples=1024)
    assert .11<r['fraction']<.19
    assert not m.training and torch.equal(rng,torch.get_rng_state())
    assert not m.past._forward_pre_hooks and not m.difference._forward_pre_hooks
    assert set(weights(c))=={'reconstruction','velocity','geometry','consistency','foot'}


def test_weighted_component_gradients_and_total_are_measured_separately():
    from walk_like_that.evaluation.conditioning_audit import gradient_rows
    m=torch.nn.Module();m.style_encoder=torch.nn.Linear(1,1,bias=False)
    m.style_encoder.weight.data.fill_(1.)
    m.decoder=torch.nn.Parameter(torch.ones(1));m.config=Config(velocity_weight=3.)
    w=m.style_encoder.weight.sum();d=m.decoder.sum()
    losses=dict(reconstruction=w.square()+d.square(),velocity=2*w,
                geometry=w*0,consistency=w*0,foot=w*0)
    losses['loss']=losses['reconstruction']+3*losses['velocity']
    rows={r['term']:r for r in gradient_rows(m,losses,{})}
    assert rows['velocity']['weighted_value']==6 and rows['velocity']['style_gradient_norm']==6
    assert rows['loss']['style_gradient_norm']==8 and rows['loss']['decoder_gradient_norm']==2
    torch.testing.assert_close(torch.tensor(rows['loss']['all_gradient_norm']),torch.tensor(68.).sqrt())
    assert all(p.grad is None for p in m.parameters())
