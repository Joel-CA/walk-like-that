import numpy as np
import pytest
from walk_like_that.evaluation.style_transition_width import transition_metrics


def test_dense_width_and_brackets():
    x=np.arange(.4,.901,.025);y=np.clip((x-.5)/.2,0,1)
    r=transition_metrics(x,y)
    assert r['width_10_90']['estimate']==pytest.approx(.16)
    assert r['width_10_90']['lower'] <= .16 <= r['width_10_90']['upper']
    assert r['crossings']['0.5']['upward_brackets'][0]['estimate']==pytest.approx(.6)


def test_sparse_endpoint_does_not_resolve_censored_width():
    x=np.array([0,.4,.5,.6,.7,.8,.9,1]);y=x.copy()
    assert transition_metrics(x,y)['width_10_90'] is None


def test_multiple_crossings_are_not_a_single_transition():
    x=np.array([.4,.5,.6,.7,.8,.9]);y=np.array([0,.6,.2,.7,.8,1])
    r=transition_metrics(x,y)
    assert r['crossings']['0.5']['status']=='ambiguous_or_censored'
    assert r['negative_variation']==pytest.approx(.4)


def test_invalid_grid_rejected():
    with pytest.raises(ValueError):transition_metrics([.5,.4],[0,1])


def test_single_bin_jump_keeps_zero_width_lower_bound():
    x=np.array([.4,.425,.45,.475,.5]);y=np.array([0,0,0,1,1])
    r=transition_metrics(x,y)
    assert r['width_10_90']['lower']==0
    assert r['width_10_90']['upper']==pytest.approx(.025)
    assert r['width_10_90']['estimate']==pytest.approx(.02)
