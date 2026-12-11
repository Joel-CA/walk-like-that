"""Reference-relative kinematic diagnostics, not style classification scores."""
import torch

from ..data.motion_repr import heading, yaw_matrix


def body_positions(features, layout):
    root, rotation, _, positions, _ = layout.split(features)
    basis = yaw_matrix(heading(rotation)).transpose(-1, -2)
    return (basis[:, None] @ (positions-root[:, None])[..., None]).squeeze(-1)


def pose_breakdown_metrics(features, reference, layout, joint_names):
    """Body-frame mean-pose errors, without assuming phase alignment."""
    delta = body_positions(features, layout).mean(0)-body_positions(reference, layout).mean(0)
    metrics = {}
    groups = dict(upper=('chest', 'neck', 'head', 'collar', 'shoulder', 'elbow', 'wrist'),
                  lower=('hip', 'knee', 'ankle', 'toe'), arms=('shoulder', 'elbow', 'wrist'))
    for group, names in groups.items():
        ids = [i for i, name in enumerate(joint_names) if i > 0 and any(s in name.lower() for s in names)]
        if ids:
            metrics[f'pose_{group}_mean_error_m'] = float(delta[ids].square().mean().sqrt())
    for i, name in enumerate(joint_names):
        if any(s in name.lower() for s in ('shoulder', 'elbow', 'wrist')):
            metrics[f'joint_{name}_mean_error_m'] = float(delta[i].square().mean().sqrt())
            for axis, value in zip(('forward', 'lateral', 'vertical'), delta[i]):
                metrics[f'joint_{name}_{axis}_mean_delta_m'] = float(value)
    return metrics


def pose_metrics(features, reference, layout, joint_names, fps):
    if not torch.isfinite(features).all():
        raise FloatingPointError('Nonfinite generated motion')
    body, ref = body_positions(features, layout), body_positions(reference, layout)
    metrics = dict(pose_mean_error_m=float((body.mean(0)-ref.mean(0)).square().mean().sqrt()),
                   pose_std_error_m=float((body.std(0, unbiased=False)-ref.std(0, unbiased=False)).square().mean().sqrt()))
    wrists = [i for i, name in enumerate(joint_names) if 'wrist' in name.lower()]
    if len(wrists) == 2:
        width = (body[:, wrists[0]]-body[:, wrists[1]]).norm(dim=-1).mean()
        ref_width = (ref[:, wrists[0]]-ref[:, wrists[1]]).norm(dim=-1).mean()
        metrics.update(wrist_separation_m=float(width), reference_wrist_separation_m=float(ref_width),
                       wrist_separation_error_m=float((width-ref_width).abs()),
                       wrist_forward_mean_m=float(body[:, wrists, 0].mean()),
                       wrist_forward_error_m=float((body[:, wrists, 0].mean()-ref[:, wrists, 0].mean()).abs()))
    # One-second windows ENDING at each timestamp, rather than cumulative means
    # that could conceal a style disappearing late in a rollout.
    for second in (1, 3, 10):
        end = round(second*fps)
        if end <= len(body):
            segment = body[end-fps:end]
            metrics[f'pose_mean_error_at_{second}s_m'] = float((segment.mean(0)-ref.mean(0)).square().mean().sqrt())
    return metrics


def rollout_metrics(features, reference, expected, layout, offsets, parents, joint_names, fps):
    root, rotation, _, positions, _ = layout.split(features)
    feet = [i for i, name in enumerate(joint_names) if 'ankle' in name.lower()]
    ref_positions = layout.split(reference)[3]
    yaw_error = heading(rotation)-torch.atan2(expected[:, 2], expected[:, 3])
    yaw_error = torch.atan2(yaw_error.sin(), yaw_error.cos())
    bones = positions[:, 1:]-positions[:, parents[1:]]
    metrics = pose_metrics(features, reference, layout, joint_names, fps)
    metrics.update(position_drift_m=float((root[:, :2]-expected[:, :2]).norm(dim=-1).mean()),
                   yaw_error_rad=float(yaw_error.abs().mean()),
                   bone_length_error_m=float((bones.norm(dim=-1)-offsets[1:].norm(dim=-1)).abs().mean()))
    if feet and len(features) > 1:
        floor = ref_positions[:, feet, 2].quantile(.05, dim=0)
        contact = positions[1:, feet, 2] <= floor+.03
        sliding = (torch.diff(positions[:, feet, :2], dim=0)*fps).norm(dim=-1)
        metrics.update(ankle_sliding_proxy_mps=float((sliding*contact).sum()/contact.sum().clamp(min=1)),
                       ankle_contact_fraction=float(contact.float().mean()))
    else:
        metrics.update(ankle_sliding_proxy_mps=0., ankle_contact_fraction=0.)
    if not all(torch.isfinite(torch.tensor(v)) for v in metrics.values()):
        raise FloatingPointError('Nonfinite kinematic metrics')
    return metrics
