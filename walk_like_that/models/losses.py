"""Versioned objectives; see experiments/reproduction/OBJECTIVE_V1.md."""
import hashlib
import json
import torch
from torch.nn import functional as F
from ..data.motion_repr import forward_kinematics


def resolve_foot_indices(config, joint_names):
    if config.loss_version == 'legacy_v1':
        return [i for i, n in enumerate(joint_names) if any(k in n.lower() for k in ('ankle', 'foot'))]
    if any(joint_names.count(n) != 1 for n in config.foot_joint_names):
        raise ValueError('Configured contact joints must occur exactly once in the skeleton')
    return [joint_names.index(n) for n in config.foot_joint_names]


def objective_provenance(config):
    spec = dict(version=config.loss_version, fps=config.fps,
                velocity_weight=config.velocity_weight, consistency_weight=config.consistency_weight,
                foot_weight=config.foot_weight, foot_contact_mode=config.foot_contact_mode)
    if config.loss_version == 'camdm_adapted_v1':
        spec.update(geometry_weight=config.geometry_weight, foot_joint_names=config.foot_joint_names,
                    contact_displacement_m_per_frame=.01, derivatives='per_frame_no_fps',
                    contact_reduction='xyz_mean_including_noncontacts',
                    geometry='predicted_fk_to_target_explicit_positions',
                    consistency='predicted_fk_to_predicted_explicit_positions_and_matrices',
                    velocity='root_and_joint_6d_differences_plus_fk_position_differences',
                    status='documented_adaptation_not_verified_author_objective')
    checksum = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(spec=spec, sha256=checksum)


def validate_objective_checkpoint(saved, config):
    recorded = saved.get('objective')
    if recorded is None and config.loss_version == 'legacy_v1':
        return  # Historical checkpoints predate versioned objective metadata.
    if recorded != objective_provenance(config):
        raise ValueError('Checkpoint objective provenance is missing or inconsistent')


def motion_loss(prediction, target, layout, offsets, parents, config):
    if config.loss_version == 'camdm_adapted_v1':
        return adapted_motion_loss(prediction, target, layout, offsets, parents, config)
    root, rot, joints, pos, rots = layout.split(prediction)
    _, _, _, target_pos, _ = layout.split(target)
    local = torch.cat((rot.unsqueeze(-3), joints), -3)
    fk_pos, fk_rot = forward_kinematics(local, root, offsets[:, None], parents)
    reconstruction = F.mse_loss(prediction, target)
    velocity = F.mse_loss(torch.diff(pos, dim=1)*config.fps, torch.diff(target_pos, dim=1)*config.fps)
    consistency = F.mse_loss(fk_pos, pos) + F.mse_loss(fk_rot, rots)
    # Legacy height contact assumes a ground-level heel marker. 100STYLE's
    # ankle joint centers are above the sole. CAMDM instead uses reference
    # foot displacement <= 1 cm/frame; expose that as an explicit ablation.
    feet = getattr(config, 'foot_indices', [])
    if feet:
        if config.foot_contact_mode == 'velocity':
            contact = torch.diff(target_pos[:, :, feet], dim=1).norm(dim=-1) <= 0.01
        else:
            contact = target_pos[:, 1:, feet, 2] < 0.01
        speed2 = (torch.diff(pos[:, :, feet, :2], dim=1)*config.fps).square().sum(-1)
        foot = (speed2*contact).sum() / contact.sum().clamp(min=1)
        contact_fraction = contact.float().mean()
    else:
        foot = prediction.sum()*0
        contact_fraction = foot.detach()
    total = reconstruction + config.velocity_weight*velocity + config.consistency_weight*consistency + config.foot_weight*foot
    return dict(loss=total, reconstruction=reconstruction, velocity=velocity,
                consistency=consistency, foot=foot, contact_fraction=contact_fraction)


def adapted_motion_loss(prediction, target, layout, offsets, parents, config):
    """CAMDM-derived per-frame losses adapted to Eq. 6's redundant state.

    Contact supervision uses named FK joint centres, not invented heel points.
    Redundant-field consistency is an explicit interpretation of the paper.
    Every component is averaged independently; no FPS factor or contact-count
    renormalization is applied. All temporal differences stay within the future.
    """
    if prediction.shape != target.shape or prediction.shape[1] < 2:
        raise ValueError('Loss requires matching windows with at least two future frames')
    feet = getattr(config, 'foot_indices', [])
    if len(feet) != len(config.foot_joint_names) or not feet:
        raise ValueError('Resolve explicit contact joints before computing the adapted loss')
    root, rot, joints, pos, rots = layout.split(prediction)
    tr, trot, tjoints, target_pos, _ = layout.split(target)
    fk_pos, fk_rot = forward_kinematics(torch.cat((rot.unsqueeze(-3), joints), -3), root, offsets[:, None], parents)
    target_fk, _ = forward_kinematics(torch.cat((trot.unsqueeze(-3), tjoints), -3), tr, offsets[:, None], parents)
    reconstruction = F.mse_loss(prediction, target)
    rotation_velocity = F.mse_loss(torch.diff(prediction[..., 3:layout.joint_rot.stop], dim=1),
                                   torch.diff(target[..., 3:layout.joint_rot.stop], dim=1))
    fk_velocity = F.mse_loss(torch.diff(fk_pos, dim=1), torch.diff(target_fk, dim=1))
    geometry = F.mse_loss(fk_pos, target_pos)
    consistency = F.mse_loss(fk_pos, pos) + F.mse_loss(fk_rot, rots)
    contact = torch.diff(target_fk[:, :, feet], dim=1).norm(dim=-1) <= .01
    displacement = torch.diff(fk_pos[:, :, feet], dim=1)
    foot = (displacement.square()*contact[..., None]).mean()
    velocity = rotation_velocity + fk_velocity
    total = (reconstruction + config.velocity_weight*velocity + config.geometry_weight*geometry
             + config.consistency_weight*consistency + config.foot_weight*foot)
    return dict(loss=total, reconstruction=reconstruction, velocity=velocity,
                rotation_velocity=rotation_velocity, fk_velocity=fk_velocity,
                geometry=geometry, consistency=consistency, foot=foot,
                contact_fraction=contact.float().mean())
