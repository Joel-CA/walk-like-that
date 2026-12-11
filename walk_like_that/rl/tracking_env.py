"""MuJoCo spherical-joint tracking baseline, driven by offline diffusion rollouts.

This procedural embodiment is a reproducible baseline, not the authors' humanoid
asset or their Isaac Gym setup. Joint names/topology come from the dataset.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
import torch
from scipy.spatial.transform import Rotation
from ..data.motion_repr import MotionLayout, transform_motion, heading, yaw_matrix
from .rewards import tracking_reward


def skeleton_xml(offsets, parents, fps):
    root = ET.Element('mujoco', model='100style_tracker')
    ET.SubElement(root, 'compiler', angle='radian')
    ET.SubElement(root, 'option', timestep=str(1/(fps*4)), gravity='0 0 -9.81', integrator='implicitfast')
    default = ET.SubElement(root, 'default')
    ET.SubElement(default, 'joint', damping='2', armature='.02')
    ET.SubElement(default, 'geom', density='600', friction='.5 .005 .0001', contype='1', conaffinity='2')
    world = ET.SubElement(root, 'worldbody')
    ET.SubElement(world, 'geom', type='plane', size='200 200 .1', contype='2', conaffinity='1')
    ET.SubElement(world, 'light', pos='0 0 5')
    bodies = []
    for j, parent in enumerate(parents):
        body = ET.SubElement(world if parent < 0 else bodies[parent], 'body', name=f'b{j}',
                             pos='0 0 1' if parent < 0 else ' '.join(map(str, offsets[j])))
        if parent < 0:
            ET.SubElement(body, 'freejoint', name='root')
        else:
            ET.SubElement(body, 'joint', name=f'j{j}', type='ball')
        children = [k for k, p in enumerate(parents) if p == j]
        for child in children:
            if np.linalg.norm(offsets[child]) > 1e-4:
                ET.SubElement(body, 'geom', type='capsule', size='.035',
                              fromto='0 0 0 '+' '.join(map(str, offsets[child])))
        # All bodies need positive inertia, including zero-length helper bones.
        ET.SubElement(body, 'geom', type='sphere', size='.04', mass='.2')
        bodies.append(body)
    return ET.tostring(root, encoding='unicode')


class TrackingEnv:
    def __init__(self, motions, seed=42):
        paths = sorted(Path(motions).glob('*.npz'))
        if not paths:
            raise ValueError('No offline reference .npz motions found')
        self.clips = []
        for path in paths:
            with np.load(path) as clip:
                self.clips.append({k: clip[k] for k in clip.files})
        first = self.clips[0]
        self.parents = first['parents'].tolist()
        self.names = first['joint_names'].tolist()
        self.offsets = first['offsets']
        self.fps = float(first['fps'])
        self.layout = MotionLayout(len(self.parents))
        for clip in self.clips:
            if (clip['parents'].tolist() != self.parents or clip['joint_names'].tolist() != self.names
                or not np.allclose(clip['offsets'], self.offsets) or float(clip['fps']) != self.fps):
                raise ValueError('Reference clips must share skeleton, offsets and FPS')
            if len(clip['features']) < 3 or clip['features'].shape[1] != self.layout.dim:
                raise ValueError('Invalid reference feature shape')
        self.model = mujoco.MjModel.from_xml_string(skeleton_xml(self.offsets, self.parents, self.fps))
        self.sim = mujoco.MjData(self.model)
        self.body_ids = np.array([mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f'b{i}') for i in range(len(self.parents))])
        self.action_dim = 3*(len(self.parents)-1)
        self.rng = np.random.default_rng(seed)
        self.previous = np.zeros(self.action_dim)
        self.previous2 = self.previous.copy()
        self.groups = []
        upper, lower, ankle = [], [], []
        for j, name in enumerate(self.names[1:]):
            if any(key in name.lower() for key in ('ankle', 'foot', 'toe')):
                ankle.append(j)
            elif any(key in name.lower() for key in ('hip', 'knee', 'leg')):
                lower.append(j)
            else:
                upper.append(j)
        self.groups = [('upper_joints', upper, 5., .5), ('lower_joints', lower, 1., .5), ('ankle_joints', ankle, 1., 1.)]
        self.observation_dim = len(self.reset())

    def _qpos(self, feature):
        root, rotation, joints, _, _ = self.layout.split(torch.as_tensor(feature))
        matrices = torch.cat((rotation[None], joints)).numpy()
        quats = Rotation.from_matrix(matrices).as_quat()[:, [3, 0, 1, 2]]
        return np.concatenate((root.numpy(), quats.flatten())).astype(np.float64)

    def reset(self):
        self.clip = self.clips[self.rng.integers(len(self.clips))]
        self.frame = int(self.rng.integers(len(self.clip['features'])-2))
        initial_clip, initial_frame = self.clip, self.frame
        if self.rng.random() < .2:
            initial_clip = self.clips[self.rng.integers(len(self.clips))]
            initial_frame = int(self.rng.integers(len(initial_clip['features'])-2))
        mujoco.mj_resetData(self.model, self.sim)
        self.sim.qpos[:] = self._qpos(initial_clip['features'][initial_frame])
        next_q = self._qpos(initial_clip['features'][initial_frame+1])
        mujoco.mj_differentiatePos(self.model, self.sim.qvel, 1/self.fps, self.sim.qpos, next_q)
        mujoco.mj_forward(self.model, self.sim)
        self.previous[:] = 0
        self.previous2[:] = 0
        return self.observation()

    def _target(self, frame=None):
        frame = self.frame if frame is None else frame
        feature = self.clip['features'][frame]
        parts = self.layout.split(torch.as_tensor(feature))
        root, rot, joints, positions, rots = [x.numpy() for x in parts]
        prev = self.clip['features'][max(0, frame-1)]
        prev_rot = self.layout.split(torch.as_tensor(prev))[1].numpy()
        omega = Rotation.from_matrix(rot @ prev_rot.T).as_rotvec()*self.fps
        return dict(root=root, rotation=rot, joints=Rotation.from_matrix(joints).as_rotvec(),
                    positions=positions, rotations=rots, velocity=(feature[:3]-prev[:3])*self.fps, omega=omega)

    def observation(self):
        rotation = self.sim.xmat[self.body_ids[0]].reshape(3, 3)
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        basis = yaw_matrix(torch.tensor(yaw)).numpy().T
        gravity = rotation.T @ np.array([0., 0., -1.])
        joint_rot = Rotation.from_quat(self.sim.qpos[7:].reshape(-1, 4)[:, [1, 2, 3, 0]]).as_rotvec().flatten()
        proprio = np.concatenate((joint_rot, self.sim.qvel[6:], basis @ (rotation @ self.sim.qvel[3:6]), gravity, self.previous, self.previous2))
        goal_frame = min(self.frame+1, len(self.clip['features'])-1)
        prev = torch.tensor(self.clip['features'][self.frame])
        origin = prev[:3].clone()
        origin[2] = 0
        goal = transform_motion(torch.tensor(self.clip['features'][goal_frame]), self.layout, origin,
                                heading(self.layout.split(prev)[1]), inverse=True).numpy()
        goal_basis = yaw_matrix(heading(self.layout.split(prev)[1])).numpy().T
        target = self._target(goal_frame)
        return np.concatenate((proprio, goal, goal_basis @ target['velocity'], goal_basis @ target['omega'],
                               self.clip['commands'][goal_frame])).astype(np.float32)

    def step(self, action):
        action = np.asarray(action).reshape(-1)
        desired = Rotation.from_rotvec(action.reshape(-1, 3)).as_matrix()
        old_velocity = self.sim.qvel[6:].copy()
        torque = np.zeros(self.action_dim)
        for _ in range(4):
            actual = Rotation.from_quat(self.sim.qpos[7:].reshape(-1, 4)[:, [1, 2, 3, 0]]).as_matrix()
            error = Rotation.from_matrix(actual.transpose(0, 2, 1) @ desired).as_rotvec().flatten()
            torque = np.clip(100.*error-5.*self.sim.qvel[6:], -150., 150.)
            self.sim.qfrc_applied[6:] = torque
            mujoco.mj_step(self.model, self.sim)
        mujoco.mj_forward(self.model, self.sim)
        rotation = self.sim.xmat[self.body_ids[0]].reshape(3, 3)
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        velocity = self.sim.qvel[:3].copy()
        state = dict(root=self.sim.qpos[:3], rotation=rotation, velocity=velocity,
                     omega=rotation @ self.sim.qvel[3:6], local_velocity=yaw_matrix(torch.tensor(yaw)).numpy().T @ velocity,
                     joints=Rotation.from_quat(self.sim.qpos[7:].reshape(-1, 4)[:, [1, 2, 3, 0]]).as_rotvec(),
                     positions=self.sim.xpos[self.body_ids], rotations=self.sim.xmat[self.body_ids].reshape(-1, 3, 3))
        self.frame += 1
        reward, terms = tracking_reward(state, self._target(), self.clip['commands'][self.frame], action,
                                       self.previous, self.previous2, (self.sim.qvel[6:]-old_velocity)*self.fps,
                                       torque, self.groups)
        fallen = False
        head = next((i for i, n in enumerate(self.names) if 'head' in n.lower()), 0)
        for contact in self.sim.contact:
            bodies = {int(self.model.geom_bodyid[contact.geom1]), int(self.model.geom_bodyid[contact.geom2])}
            if 0 in bodies and (self.body_ids[0] in bodies or self.body_ids[head] in bodies):
                fallen = True
        done = fallen or self.frame >= len(self.clip['features'])-1 or not np.isfinite(self.sim.qpos).all()
        self.previous2, self.previous = self.previous.copy(), action.copy()
        observation = self.observation()
        return observation, reward, done, terms
