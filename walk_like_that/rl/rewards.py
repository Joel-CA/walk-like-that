"""Humanoid reward weights from Table A.1."""
import numpy as np


def tracking_reward(state, target, command, action, previous, previous2, acceleration, torque, groups):
    kernel = lambda a, b, sigma: np.exp(-np.square(a-b).sum()/sigma)
    terms = dict(root_position=kernel(state['root'], target['root'], .1),
                 root_orientation=kernel(state['rotation'], target['rotation'], .5),
                 root_linear_velocity=kernel(state['velocity'], target['velocity'], 1.),
                 root_angular_velocity=kernel(state['omega'], target['omega'], 1.),
                 body_positions=kernel(state['positions'], target['positions'], 1.),
                 body_orientations=kernel(state['rotations'], target['rotations'], 2.5),
                 alive=1., joystick_linear=5*kernel(state['local_velocity'][:2], command[:2], .25),
                 joystick_yaw=5*np.exp(-(state['omega'][2]-command[2])**2/.25),
                 action_rate=-.01*np.square(action-previous).sum(),
                 action_acceleration=-.01*np.square(action-2*previous+previous2).sum(),
                 joint_acceleration=-1e-5*np.square(acceleration).sum(),
                 torque=-1e-5*np.square(torque).sum())
    for name, indices, weight, sigma in groups:
        terms[name] = weight*kernel(state['joints'][indices], target['joints'][indices], sigma) if len(indices) else 0.
    return float(sum(terms.values())), terms
