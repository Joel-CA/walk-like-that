"""Matplotlib animation of generated world-space link positions."""
import numpy as np


def preview_motion(path):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from ..data.motion_repr import MotionLayout
    with np.load(path) as motion:
        features, parents, fps = motion['features'], motion['parents'], float(motion['fps'])
    layout = MotionLayout(len(parents))
    positions = features[:, layout.positions].reshape(len(features), -1, 3)
    figure = plt.figure()
    axes = figure.add_subplot(projection='3d')
    lines = [axes.plot([], [], [])[0] for _ in parents[1:]]
    def draw(frame):
        pose = positions[frame]
        for j, line in enumerate(lines, 1):
            endpoints = pose[[parents[j], j]]
            line.set_data_3d(*endpoints.T)
        center = pose[0]
        axes.set(xlim=(center[0]-1, center[0]+1), ylim=(center[1]-1, center[1]+1), zlim=(0, 2.5))
        return lines
    animation = FuncAnimation(figure, draw, frames=len(features), interval=1000/fps)
    plt.show()
    return animation
