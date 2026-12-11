"""Audit source BVH -> saved features -> world/FK reconstruction independently."""
import argparse
import json
from pathlib import Path
import pickle

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from .benchmark import digest
from .training_preview import render_comparison
from .reference_diagnostics import native_commands
from ..data.bvh_parser import parse_bvh
from ..data.motion_repr import MotionLayout, forward_kinematics, heading, transform_motion
from ..demo import motion_features
from ..inference.rollout import command_trajectory
from ..utils.rotation import quat_to_rotmat


def canonical_name(filename):
    return '/'.join(Path(filename).parts[-2:])


def source_world(bvh, start, stop, fps):
    """Float64 NumPy FK in source axes; does not call production conversion/FK."""
    channels = bvh.channel_data[start:stop].astype(np.float64)
    times = np.arange(stop-start)*bvh.frame_time
    target_times = np.arange(int(np.floor(times[-1]*fps))+1)/fps
    root_joint = bvh.joints[0]
    translation = np.zeros((len(target_times), 3))
    for i, ch in enumerate(root_joint.channels):
        if ch.lower().endswith('position'):
            translation[:, 'XYZ'.index(ch[0].upper())] = np.interp(
                target_times, times, channels[:, root_joint.channel_offset+i])
    global_positions, global_rotations, local = [], [], []
    for j, joint in enumerate(bvh.joints):
        indices = [i for i,ch in enumerate(joint.channels) if ch.lower().endswith('rotation')]
        order = ''.join(joint.channels[i][0].upper() for i in indices)
        rot = Slerp(times, Rotation.from_euler(order, channels[:, [joint.channel_offset+i for i in indices]], degrees=True))(target_times).as_matrix()
        local.append(rot)
        if j == 0:
            global_positions.append(translation+joint.offset)
            global_rotations.append(rot)
        else:
            if any(ch.lower().endswith('position') and np.any(channels[:,joint.channel_offset+i] != 0)
                   for i,ch in enumerate(joint.channels)):
                raise ValueError('Animated child translation in source audit')
            parent = joint.parent_idx
            global_positions.append(global_positions[parent]+np.einsum('tij,j->ti',global_rotations[parent],joint.offset))
            global_rotations.append(global_rotations[parent]@rot)
    basis = np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
    return (np.stack(global_positions,1)@basis.T*.01,
            basis@np.stack(local,1)@basis.T)


def audit(data_path, bvh_root, output, segments, past_frames=10, horizon=300, fps=30, video=True):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    with open(data_path,'rb') as f:
        data=pickle.load(f)
    if data['fps'] != fps:
        raise ValueError('Source audit FPS mismatch')
    motions = {canonical_name(m['filename']): m for m in data['motions']}
    parents=data['parent_indices']; layout=MotionLayout(len(parents))
    records=[]; pictures=[[],[],[],[]]; titles=[[],[],[],[]]
    for segment in segments:
        m=motions[segment['filename']]
        if m['style_name'] in data['holdout_styles']:
            raise ValueError('Source audit only permits seen styles')
        path=Path(bvh_root)/segment['filename']; bvh=parse_bvh(path)
        if bvh.joint_names != data['joint_names'] or [j.parent_idx for j in bvh.joints] != parents:
            raise ValueError('Source skeleton differs')
        world, source_local=source_world(bvh,m['source_start'],m['source_stop'],fps)
        root=torch.from_numpy(m['global_root_positions'])
        local=quat_to_rotmat(torch.from_numpy(m['local_joint_rotations']))
        offsets=torch.from_numpy(m['offsets'])
        stored_world,_=forward_kinematics(local,root,offsets,parents)
        if world.shape != tuple(stored_world.shape):
            raise ValueError('Source and saved frame counts differ')
        start=segment['start']; count=past_frames+horizon; anchor=start+past_frames-1
        features=motion_features(m,parents,start,count,past_frames-1)
        origin=root[anchor].clone();origin[2]=0
        recovered=transform_motion(features,layout,origin,heading(local[anchor,0]))
        r,rot,joints,pos,_=layout.split(recovered)
        decoded_fk,_=forward_kinematics(torch.cat((rot[:,None],joints),1),r,offsets,parents)
        reference=motion_features(m,parents,segment['reference_start'],segment['reference_length'])
        refpos=layout.split(reference)[3].numpy()
        command_error=(command_trajectory(native_commands(features,layout,past_frames,fps),fps)-torch.cat((features[past_frames:,:2],heading(layout.split(features[past_frames:])[1]).sin()[:,None],heading(layout.split(features[past_frames:])[1]).cos()[:,None]),-1)).abs().max()
        metrics=dict(source_saved_position_max_m=float(np.linalg.norm(stored_world.numpy()-world,axis=-1).max()),
                     source_saved_rotation_max_abs=float(np.max(np.abs(local.numpy()-source_local))),
                     encoded_world_position_max_m=float((pos-stored_world[start:start+count]).norm(dim=-1).max()),
                     decoded_fk_position_max_m=float((decoded_fk-stored_world[start:start+count]).norm(dim=-1).max()),
                     native_trajectory_max_abs=float(command_error))
        if not all(np.isfinite(v) for v in metrics.values()):raise FloatingPointError('Nonfinite source reconstruction')
        records.append({**segment,'source_sha256':digest(path),'source_start':m['source_start'],'source_stop':m['source_stop'],
                        'source_frames':m['source_frames'],'stored_frames':len(root),'metrics':metrics})
        # Align only the world heading for visual comparison; exact errors above are unaligned.
        basis=np.array([[np.cos(float(heading(local[anchor,0]))),-np.sin(float(heading(local[anchor,0]))),0],
                        [np.sin(float(heading(local[anchor,0]))),np.cos(float(heading(local[anchor,0]))),0],[0,0,1]])
        views=[(world[start+past_frames:start+count]-origin.numpy())@basis,
               layout.split(features[past_frames:])[3].numpy(),
               (decoded_fk[past_frames:].numpy()-origin.numpy())@basis,
               np.tile(refpos,(int(np.ceil(horizon/len(refpos))),1,1))[:horizon]]
        for i,(view,title) in enumerate(zip(views,('source BVH','encoded positions','decoded rotation FK','separate reference (looped)'))):
            pictures[i].append(view);titles[i].append(f'{m["style_name"]}: {title}')
        np.savez_compressed(output/f'{m["style_name"]}.npz',source=views[0],encoded=views[1],decoded_fk=views[2],separate_reference=views[3])
    report={'dataset_sha256':digest(data_path),'segments':records,'fps':fps,'past_frames':past_frames,'horizon':horizon,
            'method':'Independent float64 source-axis FK; production quaternion/6D/world/FK paths; exact unaligned errors',
            'caveat':'Uses existing hierarchy parser and SciPy Euler/Slerp convention; not an independent BVH reader.'}
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if video:render_comparison(pictures,titles,parents,output/'source_roundtrip.gif',fps,'Source round-trip | exact target versus separate style reference')
    print(json.dumps({r['style']:r['metrics'] for r in records},indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True);p.add_argument('--bvh-root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--protocol',required=True);p.add_argument('--no-video',action='store_true')
    a=p.parse_args();spec=json.loads(Path(a.protocol).read_text())
    audit(a.data,a.bvh_root,a.output,spec['segments'],spec['past_frames'],spec['horizon'],spec['fps'],not a.no_video)


if __name__=='__main__': main()
