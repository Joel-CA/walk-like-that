"""Analytical values/gradients for the audited legacy loss, not author-code parity."""
import pytest
import torch

from walk_like_that.config import Config
from walk_like_that.data.motion_repr import MotionLayout, pack
from walk_like_that.models.losses import motion_loss


def example(height=.1):
    layout = MotionLayout(2)
    root = torch.zeros(1, 5, 3, dtype=torch.float64)
    rot = torch.eye(3, dtype=torch.float64).expand(1, 5, 3, 3)
    pos = root[:, :, None].expand(-1, -1, 2, -1).clone(); pos[:, :, 1, 2] = height
    target = pack(root, rot, rot[:, :, None], pos, rot[:, :, None].expand(-1, -1, 2, -1, -1))
    offsets = torch.tensor([[[0., 0., 0.], [0., 0., height]]], dtype=torch.float64)
    return layout, target, offsets


def test_velocity_and_contact_loss_units_and_gradients():
    layout, target, offsets = example()
    c = Config(foot_contact_mode='velocity'); c.foot_indices = [1]
    index = layout.positions.start+3
    pred = target.clone(); pred[0, :, index] += torch.arange(5)*.01
    pred.requires_grad_()
    losses = motion_loss(pred, target, layout, offsets, [-1, 0], c)
    # One of six link-position coordinates changes by .01 m per frame.
    assert float(losses['velocity']) == pytest.approx(.3**2/6)
    assert float(losses['foot']) == pytest.approx(.3**2)
    assert float(losses['contact_fraction']) == 1.
    grad = torch.autograd.grad(losses['foot'], pred)[0]
    expected = torch.tensor([-4.5, 0., 0., 0., 4.5], dtype=torch.float64)
    torch.testing.assert_close(grad[0, :, index], expected, atol=2e-6, rtol=2e-6)
    c.fps = 60
    twice = motion_loss(pred, target, layout, offsets, [-1, 0], c)
    assert float(twice['velocity']) == pytest.approx(4*float(losses['velocity']))
    assert float(twice['foot']) == pytest.approx(4*float(losses['foot']))


@pytest.mark.parametrize('mode', ['height', 'velocity'])
def test_stationary_contact_has_zero_penalty_but_positive_coverage(mode):
    layout, target, offsets = example(height=0.)
    c = Config(foot_contact_mode=mode); c.foot_indices = [1]
    losses = motion_loss(target, target, layout, offsets, [-1, 0], c)
    assert float(losses['foot']) == 0 and float(losses['contact_fraction']) == 1
    assert float(losses['loss']) == pytest.approx(0.)


def test_empty_contact_masks_have_zero_finite_gradient():
    layout, target, offsets = example(height=.1)
    c = Config(foot_contact_mode='height'); c.foot_indices = [1]
    pred = target.clone(); pred[0, :, layout.positions.start+3] += torch.arange(5)*.01
    pred.requires_grad_()
    losses = motion_loss(pred, target, layout, offsets, [-1, 0], c)
    assert float(losses['contact_fraction']) == float(losses['foot']) == 0
    grad = torch.autograd.grad(losses['foot'], pred)[0]
    assert torch.isfinite(grad).all() and (grad == 0).all()
    # Contact depends on target motion: fast reference motion remains unselected
    # even when a prediction is stationary (the reverse would hide sliding).
    c.foot_contact_mode = 'velocity'
    moving = target.clone(); moving[0, :, layout.positions.start+3] += torch.arange(5)*.02
    losses = motion_loss(pred, moving, layout, offsets, [-1, 0], c)
    assert float(losses['contact_fraction']) == float(losses['foot']) == 0
