"""Autoregression in a moving heading frame with K-frame spherical blending."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp
from ..data.motion_repr import heading, transform_motion, pack, yaw_matrix
from .velocity_correction import VelocityCorrection


def blend(old, new, layout):
    count = min(len(old), len(new))
    if not count:
        return new
    result = new.clone()
    a = layout.split(old[:count])
    b = layout.split(new[:count])
    w = torch.arange(1, count+1, device=new.device, dtype=new.dtype) / (count+1)
    def rotation_blend(first, second):
        shape = first.shape
        flat_a = first.detach().cpu().numpy().reshape(count, -1, 3, 3)
        flat_b = second.detach().cpu().numpy().reshape(count, -1, 3, 3)
        matrices = np.empty_like(flat_a)
        for frame in range(count):
            for joint in range(flat_a.shape[1]):
                pair = Rotation.from_matrix(np.stack((flat_a[frame, joint], flat_b[frame, joint])))
                matrices[frame, joint] = Slerp([0, 1], pair)(float(w[frame])).as_matrix()
        return torch.as_tensor(matrices.reshape(shape), device=new.device, dtype=new.dtype)
    root = torch.lerp(a[0], b[0], w[:, None])
    pos = torch.lerp(a[3], b[3], w[:, None, None])
    result[:count] = pack(root, rotation_blend(a[1], b[1]), rotation_blend(a[2], b[2]),
                          pos, rotation_blend(a[4], b[4]))
    return result


def command_trajectory(commands, fps):
    """Integrate heading-local commands to xy + sin/cos yaw in the call frame."""
    from ..data.motion_repr import yaw_matrix
    position = torch.zeros(2, device=commands.device)
    yaw = torch.zeros((), device=commands.device)
    states = []
    for command in commands:
        position = position + yaw_matrix(yaw)[:2, :2] @ command[:2] / fps
        yaw = yaw + command[2]/fps
        states.append(torch.cat((position, yaw.sin()[None], yaw.cos()[None])))
    return torch.stack(states)


@torch.no_grad()
def rollout(model, diffusion, seed, reference, commands, style_weight=2., past_weight=-1.,
            correction=True, latent_schedule=None, state=None, style_change_frames=()):
    """Return world states for every command frame. Style latents may change per call.

    seed: (P,D) world states. reference: (S,D) in its own heading frame.
    commands: (N,3) heading-local vx,vy,yaw rate. No simulator feedback is used.
    """
    model.eval()
    c, layout = model.config, model.layout
    if len(seed) < c.past_frames or len(commands) == 0:
        raise ValueError('Need a full past window and nonempty commands')
    boundaries = tuple(style_change_frames)
    if (list(boundaries) != sorted(set(boundaries)) or
        any(not isinstance(i, int) or not 0 < i < len(commands) for i in boundaries)):
        raise ValueError('Style change frames must be unique increasing interior frame indices')
    latent = model.encode_style(reference[None]) if latent_schedule is None else latent_schedule(0)
    world = seed.clone() if state is None or 'world' not in state else state['world']
    controller = VelocityCorrection(world[-1, :2], heading(layout.split(world[-1])[1]),
                                    c.future_frames, c.past_frames, c.fps)
    if state is not None and 'controller' in state:
        controller = state['controller']
    pending = seed[:0] if state is None else state.get('pending', seed[:0])
    outputs, desired, corrected_commands = [], [], []
    conditions, local_conditions, anchors, call_starts, joystick_path = [], [], [], [], []
    unbounded_position = world[-1, :2].clone() if state is None else state.get('unbounded_position', world[-1, :2]).clone()
    unbounded_yaw = heading(layout.split(world[-1])[1]).clone() if state is None else state.get('unbounded_yaw', heading(layout.split(world[-1])[1])).clone()
    frame_offset = 0 if state is None else state.get('frame_offset', 0)
    index = 0
    while index < len(commands):
        current = world[-1]
        yaw = heading(layout.split(current)[1])
        origin = current[:3].clone()
        origin[2] = 0
        local_past = transform_motion(world[-c.past_frames:], layout, origin, yaw, inverse=True)
        future_commands = commands[index:index+c.future_frames].clone()
        if len(future_commands) < c.future_frames:
            future_commands = torch.cat((future_commands, future_commands[-1:].expand(c.future_frames-len(future_commands), -1)))
        if correction:
            if not controller.errors:
                controller.observe(current[:2], yaw)
            adjusted = controller.correct(future_commands[0], current[:2], yaw)
            future_commands += adjusted-future_commands[0].clone()
        trajectory = command_trajectory(future_commands, c.fps)
        local_conditions.append(trajectory.clone())
        anchors.append(torch.cat((origin[:2], yaw.reshape(1))))
        call_starts.append(frame_offset+index)
        if latent_schedule is not None:
            latent = latent_schedule(index)
        generated = diffusion.sample(model, local_past[None], trajectory[None], latent,
                                      style_weight, past_weight)[0]
        generated = transform_motion(generated, layout, origin, yaw)
        generated = blend(pending, generated, layout)
        stride = c.future_frames-c.overlap
        # Trigger early after F/2 frames if an incoming velocity command changes.
        changes = (commands[index+1:min(index+stride+1, len(commands))] != commands[index]).any(-1)
        changed_at = torch.nonzero(changes).flatten()+1
        if len(changed_at):
            stride = min(stride, max(c.future_frames//2, int(changed_at[0])))
        stride = min(stride, len(commands)-index)
        upcoming = [frame-index for frame in boundaries if frame > index]
        if upcoming:
            stride = min(stride, upcoming[0])
        committed = generated[:stride]
        xy = (yaw_matrix(yaw)[:2, :2] @ trajectory[:stride, :2].T).T + origin[:2]
        angles = yaw + torch.atan2(trajectory[:stride, 2], trajectory[:stride, 3])
        angles = torch.atan2(angles.sin(), angles.cos())
        conditions.append(torch.cat((xy, angles[:, None]), -1))
        corrected_commands.append(future_commands[:stride].clone())
        for frame, command in zip(committed, commands[index:index+stride]):
            unbounded_position += yaw_matrix(unbounded_yaw)[:2, :2] @ command[:2]/c.fps
            unbounded_yaw += command[2]/c.fps
            joystick_path.append(torch.cat((unbounded_position.clone(), unbounded_yaw.reshape(1).clone())))
            controller.integrate(command)
            controller.observe(frame[:2], heading(layout.split(frame)[1]))
            desired.append(torch.cat((controller.position.clone(), controller.yaw.reshape(1).clone())))
        outputs.append(committed)
        world = torch.cat((world[-c.past_frames:], committed))
        pending = generated[stride:stride+c.overlap]
        index += stride
    if state is not None:
        state.update(world=world[-c.past_frames:], controller=controller, pending=pending,
                     unbounded_position=unbounded_position, unbounded_yaw=unbounded_yaw,
                     frame_offset=frame_offset+len(commands))
    return dict(features=torch.cat(outputs), desired=torch.stack(desired),
                conditioned=torch.cat(conditions), command_trajectory=torch.stack(joystick_path),
                condition_local=torch.stack(local_conditions), condition_anchor=torch.stack(anchors),
                condition_call_start=torch.tensor(call_starts,device=commands.device,dtype=torch.long),
                commands=torch.cat(corrected_commands), user_commands=commands)
