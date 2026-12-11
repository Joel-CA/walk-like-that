"""Regression: additive style bias must survive no-grad transformer inference."""
import pytest
import torch
from torch import nn
from walk_like_that.config import Config
from walk_like_that.models.modules import AdditiveBiasEncoderLayer
from walk_like_that.models.diffusion_model import MotionModel


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_additive_bias_matches_nonfused_reference(device):
    torch.manual_seed(17)
    reference = nn.TransformerEncoderLayer(32, 4, 64, dropout=0., batch_first=True).to(device).eval()
    actual = AdditiveBiasEncoderLayer(32, 4, 64, dropout=0., batch_first=True).to(device).eval()
    actual.load_state_dict(reference.state_dict())
    x = torch.randn(2, 9, 32, device=device)
    mask = torch.zeros(9, 9, device=device)
    mask[:, 1], mask[:, 4:7] = 2., -1.
    # Grad-enabled reference deliberately avoids the broken fused layer path.
    with torch.enable_grad():
        expected = reference(x, src_mask=mask)
    with torch.no_grad():
        result = actual(x, src_mask=mask)
    torch.testing.assert_close(result, expected, atol=2e-6, rtol=2e-5)


def test_style_changes_biased_predictions_in_no_grad():
    torch.manual_seed(19)
    c = Config(latent_dim=32, ff_size=64, num_layers=2, dropout=0.,
               past_frames=3, future_frames=6, overlap=1, diffusion_steps=3)
    model = MotionModel(3, c).eval()
    x = torch.randn(1, 6, model.layout.dim)
    past = torch.randn(1, 3, model.layout.dim)
    trajectory = torch.randn(1, 6, 4)
    latent = torch.nn.functional.normalize(torch.randn(2, 32), dim=-1)
    with torch.no_grad():
        a, b = [model(x, torch.tensor([2]), past, trajectory, latent=z[None],
                      style_weight=2., past_weight=-1.) for z in latent]
    assert torch.isfinite(a).all()
    assert (a-b).abs().max() > 1e-4
