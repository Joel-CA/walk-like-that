"""Height-contact sliding measurements, with explicit measurement coverage.

Inputs are world-space points in metres, z up. The paper uses heel points;
passing ankle joint centres instead produces a proxy, not that protocol.
"""
import numpy as np


def foot_sliding_stats(positions, foot_indices, threshold=.01):
    """Measure horizontal cm/frame at contacts selected by endpoint height.

    No contacts (or no supplied points) means the score is undefined, represented
    by None for strict JSON serialization. A stationary contacting foot scores 0.
    Counts refer to foot/frame transitions, not complete frames or seconds.
    """
    positions = np.asarray(positions)
    if positions.ndim != 3 or positions.shape[-1] != 3 or len(positions) < 2:
        raise ValueError('Need positions with shape (frames >= 2, joints, 3)')
    if not np.isfinite(positions).all():
        raise ValueError('Foot positions must be finite')
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('Contact height threshold must be finite and positive')
    indices = list(foot_indices)
    if any(not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_))
           or not 0 <= i < positions.shape[1] for i in indices):
        raise ValueError('Foot indices must be valid integer joint indices')
    if len(set(indices)) != len(indices):
        raise ValueError('Foot indices must be unique')
    feet = positions[:, indices]
    contact = feet[1:, :, 2] < threshold
    displacement = np.linalg.norm(np.diff(feet[..., :2], axis=0), axis=-1)
    count, candidates = int(contact.sum()), int(contact.size)
    distance = float(displacement[contact].sum()*100)
    return dict(foot_sliding_cm=distance/count if count else None,
                contact_fraction=count/candidates if candidates else None,
                contact_count=count, candidate_count=candidates,
                displacement_sum_cm=distance,
                status='ok' if count else 'no_contacts' if candidates else 'no_foot_points')


def summarize_foot_sliding(reports):
    """Pool contact transitions across clips and retain missing-coverage counts.

    Do not average individual clip means: short clips and rare contacts would
    otherwise receive disproportionate weight. Clip boundaries are excluded.
    """
    reports = list(reports)
    if not reports:
        raise ValueError('Need at least one sliding measurement')
    count = sum(r['contact_count'] for r in reports)
    candidates = sum(r['candidate_count'] for r in reports)
    distance = sum(r['displacement_sum_cm'] for r in reports)
    undefined = sum(r['foot_sliding_cm'] is None for r in reports)
    return dict(foot_sliding_cm=distance/count if count else None,
                contact_fraction=count/candidates if candidates else None,
                contact_count=count, candidate_count=candidates,
                displacement_sum_cm=distance, clips=len(reports),
                clips_without_measurement=undefined,
                status=('partial' if undefined else 'ok') if count else
                       'no_contacts' if candidates else 'no_foot_points')


def foot_sliding(positions, foot_indices, threshold=.01):
    """Return horizontal cm/contact-frame, or None when no contacts are observed."""
    return foot_sliding_stats(positions, foot_indices, threshold)['foot_sliding_cm']
