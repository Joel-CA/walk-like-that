import pytest
import torch
from walk_like_that.inference.interactive import resolve_style, update_command


def test_style_selection_rejects_ambiguous_names():
    labels=['Neutral','SpinClock','SpinAntiClock']
    assert resolve_style(labels,' neutral ')==0
    assert resolve_style(labels,'spinanti')==2
    for value in ['spin','','missing']:
        with pytest.raises(ValueError):resolve_style(labels,value)


def test_steering_bounds_stop_and_unhandled_keys():
    command=torch.tensor([.8,0.,0.])
    for _ in range(100):
        for key in ['w','a','q']:update_command(command,key)
    torch.testing.assert_close(command,torch.tensor([1.2,.3,.6]))
    for _ in range(100):
        for key in ['s','d','e']:update_command(command,key)
    torch.testing.assert_close(command,torch.tensor([0.,-.3,-.6]))
    update_command(command,' ')
    update_command(command,'unknown')
    assert not command.any()


@pytest.mark.parametrize('other', [[1.,0.,0.], [0.,1.,0.], [-1.,0.,0.]])
def test_style_blend_endpoints_and_unit_sphere(other):
    from walk_like_that.inference.style_interpolation import slerp
    a=torch.tensor([[1.,0.,0.]]);b=torch.tensor([other])
    torch.testing.assert_close(slerp(a,b,0.),a)
    torch.testing.assert_close(slerp(a,b,1.),b)
    for weight in [.1,.5,.9]:
        value=slerp(a,b,weight)
        assert torch.isfinite(value).all()
        torch.testing.assert_close(value.norm(dim=-1),torch.ones(1))
    if other==[0.,1.,0.]:
        torch.testing.assert_close(slerp(a,b,.5),torch.tensor([[2**-.5,2**-.5,0.]]))


def test_style_blend_rejects_invalid_weights():
    from walk_like_that.inference.style_interpolation import slerp
    a=torch.tensor([[1.,0.]])
    for weight in [-.1,1.1,float('nan')]:
        with pytest.raises(ValueError):slerp(a,a,weight)
