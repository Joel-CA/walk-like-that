"""Run in the GVHMR environment; export its world-space SMPL-X body motion."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from hmr4d.utils.smplx_utils import make_smplx


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prediction',required=True,help='Trusted GVHMR hmr4d_results.pt')
    p.add_argument('--output',required=True)
    p.add_argument('--fps',type=float,required=True,help='Actual sampling rate; normalize video to 30 fps before GVHMR')
    a=p.parse_args()
    if not np.isfinite(a.fps) or a.fps<=0:p.error('FPS must be positive')
    out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    pred=torch.load(a.prediction,map_location='cpu',weights_only=False)
    params=pred['smpl_params_global']  # Deliberately reject camera-relative outputs.
    body=params['body_pose'].detach().cpu().reshape(-1,21,3)
    orient=params['global_orient'].detach().cpu().reshape(-1,1,3)
    trans=params['transl'].detach().cpu().reshape(-1,3)
    if not (len(body)==len(orient)==len(trans)):raise ValueError('Mismatched motion lengths')
    bm=make_smplx('supermotion')
    beta=params['betas'].detach().cpu().reshape(-1,10).median(0).values[None]
    with torch.no_grad():rest=bm.get_skeleton(beta)[0].numpy()
    local=Rotation.from_rotvec(torch.cat([orient,body],1).numpy().reshape(-1,3)).as_matrix().reshape(-1,22,3,3)
    parents=bm.bm.parents[:22].tolist()
    global_rot=local.copy()
    for j,parent in enumerate(parents[1:],1):global_rot[:,j]=global_rot[:,parent] @ local[:,j]
    root=trans.numpy()+rest[0]
    if not all(np.isfinite(v).all() for v in (rest,global_rot,root)):raise ValueError('Nonfinite pose estimates')
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('xb') as f:np.savez_compressed(f,format='smpl_world_v1',coordinates='x-left_y-up_z-forward_meters',fps=a.fps,rest_joints=rest,global_rotations=global_rot,root_positions=root)
    out.with_suffix('.json').write_text(json.dumps(dict(backend='GVHMR',source=str(Path(a.prediction).resolve()),source_sha256=hashlib.sha256(Path(a.prediction).read_bytes()).hexdigest(),fps=a.fps,frames=len(root),shape='median beta across sequence',note='First 22 SMPL-X body joints; world motion, not camera-relative. Model assets remain external.'),indent=2))
    print(out)

if __name__=='__main__':main()
