"""Versioned SMPL-H AMASS conversion; explicit z-up world and fitted rest geometry."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .external_reference import retarget
from .motion_repr import MotionLayout

FORMAT = 'wlt_amass_v2'
ADAPTER = 'smplh_zup_v2'
WORLD_TO_YUP = Rotation.from_euler('x', -90, degrees=True).as_matrix()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

CANONICAL_NAMES = [
    'Hips', 'Chest', 'Chest2', 'Chest3', 'Chest4', 'Neck', 'Head',
    'RightCollar', 'RightShoulder', 'RightElbow', 'RightWrist',
    'LeftCollar', 'LeftShoulder', 'LeftElbow', 'LeftWrist',
    'RightHip', 'RightKnee', 'RightAnkle', 'RightToe',
    'LeftHip', 'LeftKnee', 'LeftAnkle', 'LeftToe',
]

CANONICAL_PARENTS = [
    -1, 0, 1, 2, 3, 4, 5, 4, 7, 8, 9, 4, 11, 12, 13, 0, 15, 16, 17, 0, 19, 20, 21,
]

# Canonical 100STYLE joint offsets (meters)
CANONICAL_OFFSETS = np.array([
    [0.0, 0.0, 0.0],
    [-0.00028419, 0.0, 0.12953392],
    [0.00051622, 0.0, 0.10280254],
    [0.0, 0.0, 0.0928718],
    [0.0, 0.0, 0.0928718],
    [0.0, 0.0, 0.13296264],
    [0.00099003, 0.0, 0.08959264],
    [0.0, -0.03193511, 0.07451388],
    [0.0, -0.15792093, 0.0],
    [0.0, -0.3115184, 0.0],
    [2.321e-05, -0.25536299, 0.0],
    [0.0, 0.03193511, 0.07451388],
    [0.0, 0.15792093, 0.0],
    [0.0, 0.3115184, 0.0],
    [2.321e-05, 0.25536299, 0.0],
    [0.00014209, -0.10745749, 0.00139252],
    [-6.071e-05, 0.0, -0.437439],
    [0.00089931, 0.0, -0.43214199],
    [0.19151588, 0.0, -0.0969983],
    [0.00014209, 0.10745749, 0.00139252],
    [-6.071e-05, 0.0, -0.437439],
    [0.00089931, 0.0, -0.43214199],
    [0.19151588, 0.0, -0.0969983],
], dtype=np.float64)

# SMPL kinematic tree for the first 22 body joints
SMPL_PARENTS = [
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19,
]


@lru_cache(maxsize=8)
def load_body_geometry(filename):
    """Regress zero-pose joints and 16 shape directions from an actual SMPL-H model."""
    with np.load(filename, allow_pickle=False) as d:
        tree = d['kintree_table']
        if tree.shape != (2, 52) or list(tree[0, 1:22]) != SMPL_PARENTS[1:]:
            raise ValueError('Expected SMPL-H 52-joint body model, not SMPL or SMPL-X')
        template = np.asarray(d['v_template'], dtype=np.float64)
        regressor = np.asarray(d['J_regressor'], dtype=np.float64)[:22]
        directions = np.asarray(d['shapedirs'], dtype=np.float64)
        if directions.ndim != 3 or directions.shape[-1] < 16:
            raise ValueError('AMASS requires a model with at least 16 shape coefficients')
        rest = regressor @ template
        shaped = np.einsum('jv,vck->jck', regressor, directions[..., :16])
    if not np.isfinite(rest).all() or not np.isfinite(shaped).all():
        raise ValueError('Nonfinite body model geometry')
    return rest, shaped, file_hash(filename)


def smpl_forward_rotations(poses_rotvec):
    poses = np.asarray(poses_rotvec)
    if poses.ndim != 2 or poses.shape[1] != 156 or not np.isfinite(poses).all():
        raise ValueError('Expected finite SMPL-H poses [T,156]')
    local = Rotation.from_rotvec(poses[:, :66].reshape(-1, 3)).as_matrix().reshape(-1,22,3,3)
    result = local.copy()
    for j, parent in enumerate(SMPL_PARENTS[1:],1): result[:,j] = result[:,parent] @ local[:,j]
    return result


def preprocess_amass_trial(source, target_fps=30, names=None, parents=None, offsets=None, *, body_model_dir):
    names = list(CANONICAL_NAMES if names is None else names)
    parents = list(CANONICAL_PARENTS if parents is None else parents)
    offsets = np.asarray(CANONICAL_OFFSETS if offsets is None else offsets, dtype=np.float32)
    if isinstance(source, (str, Path)):
        with np.load(source, allow_pickle=False) as data: values = {k:data[k] for k in data.files}
    else: values = source
    poses = np.asarray(values['poses'],dtype=np.float64)
    trans = np.asarray(values['trans'],dtype=np.float64)
    fps = float(values['mocap_framerate'])  # Never silently assume 120 fps.
    beta = np.asarray(values['betas'],dtype=np.float64).reshape(-1)
    gender = np.asarray(values['gender']).item()
    if isinstance(gender, bytes): gender = gender.decode('utf8')
    if gender not in ('male','female','neutral'): raise ValueError('Unknown SMPL-H gender')
    if len(beta) != 16 or not np.isfinite(beta).all(): raise ValueError('Expected 16 finite SMPL-H betas')
    if trans.shape != (len(poses),3) or len(poses)<2 or not np.isfinite(trans).all(): raise ValueError('Invalid AMASS translation/length')
    if not np.isfinite(fps) or fps<=0 or target_fps<=0: raise ValueError('Invalid frame rate')
    model_path = Path(body_model_dir)/gender/'model.npz'
    if not model_path.is_file(): raise FileNotFoundError(f'Missing licensed SMPL-H model: {model_path}')
    base, shaped, model_sha = load_body_geometry(str(model_path.resolve()))
    rest = base + np.einsum('jck,k->jc', shaped, beta)
    # World transform acts on the left, NOT on the body-local rotations/rest skeleton.
    global_rotations = WORLD_TO_YUP @ smpl_forward_rotations(poses)
    root = (trans + rest[0]) @ WORLD_TO_YUP.T
    features, report = retarget(global_rotations, rest, root, fps, names, parents, offsets, target_fps)
    root, root_rot, joint_rot, _, _ = MotionLayout(len(names)).split(features)
    local = torch.cat([root_rot[:,None],joint_rot],dim=1).numpy()
    quats = np.roll(Rotation.from_matrix(local.reshape(-1,3,3)).as_quat(),1,axis=-1).reshape(len(features),len(names),4).astype(np.float32)
    # These arrays share one heading frame for the whole trial. Loader reanchors windows.
    h = hashlib.sha256()
    for array in (poses[:,:66],trans,beta,np.array([fps])):
        a = np.ascontiguousarray(array, dtype='<f8');h.update(str(a.shape).encode());h.update(a.tobytes())
    h.update(gender.encode())
    report.update(adapter=ADAPTER,body_model_sha256=model_sha,gender=gender,
                  body_motion_sha256=h.hexdigest(),source_frames=len(poses),source_fps=fps,target_fps=target_fps)
    return dict(features=features,local_quaternions=quats,global_root_positions=root.numpy(),
                joint_names=names,parent_indices=parents,offsets=offsets,report=report)


def write_trial(path, result, fps):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.npz.tmp')
    with temp.open('xb') as f:
        np.savez_compressed(f,format=FORMAT,adapter=ADAPTER,
            local_quaternions=result['local_quaternions'],global_root_positions=result['global_root_positions'],
            fps=fps,joint_names=result['joint_names'],parents=result['parent_indices'],offsets=result['offsets'],
            body_motion_sha256=result['report']['body_motion_sha256'],
            body_model_sha256=result['report']['body_model_sha256'])
    if path.exists(): raise FileExistsError(path)
    temp.replace(path)


def batch_preprocess_directory(input_dir,output_dir,target_fps=30,max_workers=1,*,body_model_dir,names=None,parents=None,offsets=None,strict=True):
    """Serial, bounded-memory conversion; deduplicate body motion, never reuse old caches."""
    if max_workers != 1: raise ValueError('v2 currently supports --workers 1 for deterministic bounded-memory conversion')
    source=Path(input_dir);out=Path(output_dir)
    if not source.is_dir(): raise FileNotFoundError(source)
    if out.resolve().is_relative_to(source.resolve()): raise ValueError('Output must be outside the source tree')
    out.mkdir(parents=True,exist_ok=False)
    manifest=dict(format=FORMAT,adapter=ADAPTER,status='building',fps=target_fps,entries=[],
                  preprocessor_sha256=file_hash(__file__),retarget_sha256=file_hash(Path(__file__).with_name('external_reference.py')))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    seen={};errors=[]
    for path in sorted(source.rglob('*.npz')):
        if path.name.startswith(('shape','._')): continue
        relative=str(path.relative_to(source))
        try:
            result=preprocess_amass_trial(path,target_fps,names,parents,offsets,body_model_dir=body_model_dir)
            key=result['report']['body_motion_sha256']
            origin=dict(path=relative,sha256=file_hash(path))
            if key in seen:
                seen[key]['sources'].append(origin);continue
            name=key+'.npz';write_trial(out/name,result,target_fps)
            entry=dict(path=name,sha256=file_hash(out/name),sources=[origin],**result['report'])
            manifest['entries'].append(entry);seen[key]=entry
        except Exception as error:
            errors.append(dict(path=relative,error=str(error)))
    manifest.update(status='complete' if (seen and (not errors or not strict)) else 'failed',errors=errors)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if manifest['status']!='complete': raise ValueError(f'Cache build failed; inspect {out}/manifest.json ({len(errors)} errors)')
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--body-model-dir',required=True);p.add_argument('--target-checkpoint',required=True)
    p.add_argument('--target-fps',type=int,default=30);p.add_argument('--workers',type=int,default=1);p.add_argument('--allow-errors',action='store_true')
    a=p.parse_args();saved=torch.load(a.target_checkpoint,map_location='cpu',weights_only=False)
    if a.target_fps!=saved['config']['fps']:p.error('Target FPS must match checkpoint')
    result=batch_preprocess_directory(a.input_dir,a.output_dir,a.target_fps,a.workers,body_model_dir=a.body_model_dir,
        names=saved['joint_names'],parents=saved['parents'],offsets=saved['offsets'],strict=not a.allow_errors)
    print(f"Validated cache: {len(result['entries'])} distinct motions at {a.output_dir}")

if __name__=='__main__':main()
