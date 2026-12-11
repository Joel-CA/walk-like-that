"""Known-answer contact measurements and legacy-evaluator missing-data behavior."""
import json
import pickle

import numpy as np
import pytest
import torch

from walk_like_that.evaluation.foot_sliding import (
    foot_sliding, foot_sliding_stats, summarize_foot_sliding,
)


def points(frames=5, step=.01, height=0.):
    p = np.zeros((frames, 1, 3), dtype=np.float64)
    p[:, 0, 0] = np.arange(frames)*step
    p[:, 0, 2] = height
    return p


def test_planted_sliding_and_unobserved_contact_are_distinct():
    planted = foot_sliding_stats(points(step=0), [0])
    assert planted['foot_sliding_cm'] == 0 and planted['status'] == 'ok'
    sliding = foot_sliding_stats(points(step=.01), [0])
    assert sliding['foot_sliding_cm'] == pytest.approx(1.)
    assert sliding['contact_count'] == sliding['candidate_count'] == 4
    assert sliding['contact_fraction'] == 1
    airborne = foot_sliding_stats(points(height=.1), [0])
    assert airborne['foot_sliding_cm'] is None and airborne['status'] == 'no_contacts'
    assert airborne['contact_count'] == 0 and airborne['contact_fraction'] == 0
    assert foot_sliding(points(height=.1), [0]) is None
    missing = foot_sliding_stats(points(), [])
    assert missing['foot_sliding_cm'] is None and missing['contact_fraction'] is None
    assert missing['status'] == 'no_foot_points'
    assert json.loads(json.dumps(airborne, allow_nan=False))['foot_sliding_cm'] is None


def test_contact_mask_excludes_airborne_displacement_and_reports_coverage():
    p = points()
    p[2:, 0, 0] = [10., 20., 20.03]
    p[2:4, 0, 2] = .1
    r = foot_sliding_stats(p, [0])
    # Only transitions ending in frames 1 and 4 have endpoint-height contact.
    assert r['contact_count'] == 2 and r['contact_fraction'] == .5
    assert r['foot_sliding_cm'] == pytest.approx(2.)
    threshold = points(height=.01)
    assert foot_sliding(threshold, [0]) is None  # Strictly less than 1 cm.


def test_contact_pooling_is_weighted_and_retains_undefined_clips():
    short = foot_sliding_stats(points(frames=2, step=.02), [0])
    long = foot_sliding_stats(points(frames=11, step=.01), [0])
    missing = foot_sliding_stats(points(frames=5, height=.2), [0])
    result = summarize_foot_sliding([short, long, missing])
    assert result['foot_sliding_cm'] == pytest.approx(12/11)
    assert result['contact_fraction'] == pytest.approx(11/15)
    assert result['clips_without_measurement'] == 1 and result['status'] == 'partial'
    assert summarize_foot_sliding([missing])['foot_sliding_cm'] is None


@pytest.mark.parametrize('indices', [[0, 0], [-1], [1], [.0], [True]])
def test_invalid_marker_indices_are_rejected(indices):
    with pytest.raises(ValueError, match='indices'):
        foot_sliding_stats(points(), indices)


def test_invalid_positions_are_rejected():
    p = points(); p[2, 0, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        foot_sliding_stats(p, [0])
    with pytest.raises(ValueError, match='shape'):
        foot_sliding_stats(points(frames=1), [0])


def test_evaluator_keeps_undefined_styles_in_macro_coverage(tmp_path):
    from walk_like_that.data.motion_repr import MotionLayout, heading
    from walk_like_that.demo import motion_features, save_rollout
    from walk_like_that.evaluation.style_accuracy import StyleClassifier
    from walk_like_that.evaluation.evaluate import evaluate

    torch.set_num_threads(2)
    data = dict(fps=30, parent_indices=[-1, 0], joint_names=['Hips', 'LeftAnkle'],
                styles=['Ground', 'Raised'], motions=[])
    for i, style in enumerate(data['styles']):
        q = np.zeros((32, 2, 4), dtype=np.float32); q[..., 0] = 1
        root = np.zeros((32, 3), dtype=np.float32)
        root[:, 0] = np.arange(32)*.01; root[:, 2] = 1.
        data['motions'].append(dict(style=i, style_name=style, local_joint_rotations=q,
            global_root_positions=root, offsets=np.array([[0., 0., 0.], [0., 0., -1.+i*.2]], dtype=np.float32)))
    path = tmp_path/'data.pkl'
    with path.open('wb') as f: pickle.dump(data, f)
    layout = MotionLayout(2); model = StyleClassifier(layout.dim, 2)
    checkpoint = tmp_path/'classifier.pt'
    torch.save(dict(model=model.state_dict(), styles=data['styles'], feature_dim=layout.dim,
                    fps=30, parents=data['parent_indices'], joint_names=data['joint_names']), checkpoint)
    metadata = dict(config={'fps': 30}, parents=data['parent_indices'], joint_names=data['joint_names'])
    for motion in data['motions']:
        f = motion_features(motion, data['parent_indices'])
        desired = torch.cat((f[:, :2], heading(layout.split(f)[1])[:, None]), -1)
        save_rollout(tmp_path/'generated'/f'{motion["style_name"]}.npz',
                     dict(features=f, desired=desired, commands=torch.zeros(32, 3)),
                     metadata, motion['style_name'], motion['offsets'])
    report = evaluate(path, tmp_path/'generated', checkpoint)
    assert report['per_style']['Ground']['foot_sliding_cm'] == pytest.approx(1., abs=1e-5)
    assert report['per_style']['Raised']['foot_sliding_cm'] is None
    assert report['per_style']['Raised']['foot_contact']['status'] == 'no_contacts'
    assert report['mean']['foot_sliding_cm'] is None
    assert report['protocol']['sliding_styles_defined'] == 1
    assert report['protocol']['sliding_styles_total'] == 2
    assert report['protocol']['version'] == 3
    assert report['mean']['position_error_cm'] == 0
    json.dumps(report, allow_nan=False)
