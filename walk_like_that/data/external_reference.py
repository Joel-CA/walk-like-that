"""Explicit SMPL-family world-motion to checkpoint-skeleton reference adapter.

Rotation retargeting preserves target bone lengths. Rest-pose calibration is an
approximation, especially for spine/collar joints; this is not the authors' code.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp
from .motion_repr import encode_motion, forward_kinematics

# SMPL/SMPL-X first 22 body joints. Chest3 splits the spine2--spine3 segment.
MAPPING = {'Hips': (0,), 'Chest': (3,), 'Chest2': (6,), 'Chest3': (6, 9),
           'Chest4': (9,), 'Neck': (12,), 'Head': (15,),
           'LeftCollar': (13,), 'LeftShoulder': (16,), 'LeftElbow': (18,),
           'LeftWrist': (20,), 'RightCollar': (14,), 'RightShoulder': (17,),
           'RightElbow': (19,), 'RightWrist': (21,), 'LeftHip': (1,),
           'LeftKnee': (4,), 'LeftAnkle': (7,), 'LeftToe': (10,),
           'RightHip': (2,), 'RightKnee': (5,), 'RightAnkle': (8,), 'RightToe': (11,)}
# Right-handed SMPL +x-left/+y-up/+z-forward -> x-forward/y-left/z-up.
AXES = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])


def check_rotations(r):
    if not np.isfinite(r).all() or not np.allclose(r @ r.swapaxes(-1, -2), np.eye(3), atol=2e-4) or not np.allclose(np.linalg.det(r), 1, atol=2e-4):
        raise ValueError('Rotations must be finite proper orthonormal matrices')


def align_vectors(source, target):
    """Proper rotation mapping normalized target bone vectors to source vectors."""
    source = source / np.linalg.norm(source, axis=-1, keepdims=True)
    target = target / np.linalg.norm(target, axis=-1, keepdims=True)
    if len(source) == 1 or np.linalg.matrix_rank(target, tol=1e-6) < 2:
        a, b = target[0], source[0]
        axis = np.cross(a, b); norm = np.linalg.norm(axis); dot = np.clip(a @ b, -1, 1)
        if norm < 1e-8:
            if dot > 0: return np.eye(3)
            axis = np.cross(a, np.eye(3)[np.argmin(np.abs(a))]);axis /= np.linalg.norm(axis)
            return Rotation.from_rotvec(np.pi*axis).as_matrix()
        return Rotation.from_rotvec(np.arctan2(norm, dot)*axis/norm).as_matrix()
    u, _, vh = np.linalg.svd(source.T @ target)
    return u @ np.diag([1, 1, np.linalg.det(u @ vh)]) @ vh


def retarget(rotations, rest, root, fps, names, parents, offsets, target_fps=30):
    rotations, rest, root = map(lambda x: np.asarray(x, dtype=np.float64), (rotations, rest, root))
    if rotations.ndim != 4 or rotations.shape[1:] != (22, 3, 3) or rest.shape != (22, 3) or root.shape != (len(rotations), 3):
        raise ValueError('Expected global rotations [T,22,3,3], rest joints [22,3], root positions [T,3]')
    if len(root)<2 or not np.isfinite(root).all() or not np.isfinite(rest).all() or not np.isfinite(fps) or fps <= 0:
        raise ValueError('Need finite motion with positive FPS and at least two frames')
    if set(names) != set(MAPPING) or len(names) != 23 or parents[0] != -1:
        raise ValueError('Adapter supports the audited 23-joint 100STYLE skeleton only')
    if any(p < 0 or p >= j for j,p in enumerate(parents[1:],1)):
        raise ValueError('Invalid checkpoint topology')
    offsets=np.asarray(offsets,dtype=np.float64)
    if offsets.shape != (23,3) or not np.isfinite(offsets).all() or np.any(np.linalg.norm(offsets[1:],axis=-1)<1e-6):
        raise ValueError('Invalid target offsets')
    check_rotations(rotations)
    rotations = AXES @ rotations @ AXES.T
    rest = rest @ AXES.T; root = root @ AXES.T
    times=np.arange(len(root))/fps
    newtimes=np.arange(int(np.floor(times[-1]*target_fps+1e-6))+1)/target_fps
    newtimes=np.minimum(newtimes,times[-1])
    sampled=np.stack([Slerp(times,Rotation.from_matrix(rotations[:,j]))(newtimes).as_matrix() for j in range(22)],axis=1)
    root=np.stack([np.interp(newtimes,times,root[:,k]) for k in range(3)],axis=1)
    mapped_rest=np.stack([rest[list(MAPPING[n])].mean(0) for n in names])
    globals=[]
    for name in names:
        ids=MAPPING[name]
        r=sampled[:,ids[0]]
        if len(ids)==2:
            relative=r.swapaxes(-1,-2) @ sampled[:,ids[1]]
            r=r @ Rotation.from_rotvec(Rotation.from_matrix(relative).as_rotvec()*.5).as_matrix()
        globals.append(r)
    globals=np.stack(globals,axis=1)
    calibrations=[]
    for j in range(len(names)):
        children=[k for k,p in enumerate(parents) if p==j]
        if children:
            directions=mapped_rest[children]-mapped_rest[j]
            if np.any(np.linalg.norm(directions,axis=-1)<1e-6):raise ValueError('Degenerate source rest bones')
            calibration=align_vectors(directions,offsets[children])
        else:
            # Terminal twist is unobservable from positions; inherit parent basis.
            calibration=calibrations[parents[j]]
        calibrations.append(calibration)
    globals=globals @ np.stack(calibrations)
    local=globals.copy()
    for j,p in enumerate(parents[1:],1):local[:,j]=globals[:,p].swapaxes(-1,-2) @ globals[:,j]
    source_leg=np.mean([np.linalg.norm(rest[h]-rest[k])+np.linalg.norm(rest[k]-rest[a]) for h,k,a in [(1,4,7),(2,5,8)]])
    target_leg=np.mean([sum(np.linalg.norm(offsets[names.index(side+s)]) for s in ['Knee','Ankle']) for side in ['Left','Right']])
    if source_leg<1e-5:raise ValueError('Invalid source leg length')
    scale=float(target_leg/source_leg);root*=scale
    local=torch.tensor(local,dtype=torch.float32);root=torch.tensor(root,dtype=torch.float32)
    offsets=torch.tensor(offsets,dtype=torch.float32)
    pos,_=forward_kinematics(local,root,offsets,parents)
    toes=[names.index('LeftToe'),names.index('RightToe')]
    floor=float(pos[:,toes,2].min());root[:,2]-=floor
    features=encode_motion(local,root,offsets,parents,anchor=0)
    return features, dict(scale=scale, floor_shift_m=floor, frames=len(features),
                         calibration='rest-bone direction alignment; parent basis for terminal joints; spine2/3 midpoint')


def load_reference(path, saved):
    """Load safe numeric interchange, rejecting wrong checkpoint geometry/timing."""
    with np.load(path, allow_pickle=False) as data:
        if str(data['format']) != 'wlt_reference_v1':raise ValueError('Unsupported reference format')
        if list(data['joint_names']) != saved['joint_names'] or list(data['parents']) != saved['parents']:
            raise ValueError('Reference skeleton does not match checkpoint')
        if not np.allclose(data['offsets'],saved['offsets'],atol=1e-6) or float(data['fps']) != saved['config']['fps']:
            raise ValueError('Reference offsets/FPS do not match checkpoint')
        features=torch.tensor(data['features'],dtype=torch.float32)
    n=len(saved['parents']);c=saved['config']
    if features.ndim!=2 or features.shape[1]!=15*n+3 or not c['style_min']<=len(features)<=c['style_max'] or not torch.isfinite(features).all():
        raise ValueError('Reference must contain finite features and 1–5 seconds at checkpoint FPS')
    from .motion_repr import MotionLayout
    _,root_rot,joints,pos,rot=MotionLayout(n).split(features)
    # Validate raw 6D vectors rather than silently normalizing malformed input.
    from ..utils.rotation import rotmat_to_6d
    for raw,converted in [(features[:,3:9],root_rot),(features[:,9:9+6*(n-1)].reshape(-1,n-1,6),joints),(features[:,-6*n:].reshape(-1,n,6),rot)]:
        try:
            check_rotations(converted.numpy())
        except ValueError as error:
            raise ValueError('Malformed reference rotations') from error
        if not torch.allclose(raw,rotmat_to_6d(converted),atol=2e-4):raise ValueError('Malformed reference rotations')
    fk_pos,fk_rot=forward_kinematics(torch.cat([root_rot[:,None],joints],1),features[:,:3],torch.as_tensor(saved['offsets']),saved['parents'])
    if not torch.allclose(fk_pos,pos,atol=2e-4) or not torch.allclose(fk_rot,rot,atol=2e-4):raise ValueError('Reference is not FK consistent')
    return features


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,help='smpl_world_v1 NPZ from exporter')
    p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--start',type=float,default=0.);p.add_argument('--seconds',type=float,default=4.)
    a=p.parse_args()
    if not np.isfinite(a.start) or a.start<0 or not np.isfinite(a.seconds) or a.seconds<=0:p.error('Invalid time interval')
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    with np.load(a.input,allow_pickle=False) as d:
        if str(d['format'])!='smpl_world_v1' or str(d['coordinates'])!='x-left_y-up_z-forward_meters':raise ValueError('Unsupported source format/coordinates')
        fps=float(d['fps']);start=round(a.start*fps);stop=start+round(a.seconds*fps)
        if start>=len(d['root_positions']):raise ValueError('Start is beyond the source clip')
        features,report=retarget(d['global_rotations'][start:stop],d['rest_joints'],d['root_positions'][start:stop],fps,saved['joint_names'],saved['parents'],saved['offsets'],saved['config']['fps'])
    c=saved['config']
    if not c['style_min']<=len(features)<=c['style_max']:raise ValueError('Select 1–5 seconds of reference motion')
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    with path.open('xb') as f:np.savez_compressed(f,format='wlt_reference_v1',features=features.numpy(),fps=c['fps'],joint_names=saved['joint_names'],parents=saved['parents'],offsets=saved['offsets'])
    load_reference(path,saved)
    report.update(adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(a.input).read_bytes()).hexdigest(),checkpoint_sha256=hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),start_seconds=a.start,requested_seconds=a.seconds,warning='Approximate retargeting; visually inspect before interpreting style generalization.')
    path.with_suffix('.json').write_text(json.dumps(report,indent=2))
    from ..evaluation.training_preview import render_comparison
    from .motion_repr import MotionLayout
    pos=MotionLayout(len(saved['parents'])).split(features)[3].numpy()
    render_comparison([[pos]],[['Retargeted reference']],saved['parents'],path.with_suffix('.gif'),c['fps'],'')
    print(path)

if __name__=='__main__':main()
