"""Check real SMPL-H source FK against the canonical representation; write review GIFs."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from walk_like_that.data.preprocess_amass import (
    preprocess_amass_trial,load_body_geometry,smpl_forward_rotations,SMPL_PARENTS,WORLD_TO_YUP,file_hash,
)
from walk_like_that.data.external_reference import AXES
from walk_like_that.data.motion_repr import MotionLayout
from walk_like_that.evaluation.training_preview import render_comparison


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',required=True);p.add_argument('--body-model-dir',required=True)
    p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    ckpt=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    rows=[];panels=[];titles=[]
    files=sorted(Path(args.input_dir).rglob('*poses.npz'))
    for path in files:
        with np.load(path,allow_pickle=False) as d:raw={k:d[k] for k in d.files}
        r=preprocess_amass_trial(raw,body_model_dir=args.body_model_dir,names=ckpt['joint_names'],parents=ckpt['parents'],offsets=ckpt['offsets'])
        pos=MotionLayout(len(ckpt['parents'])).split(r['features'])[3].numpy()
        gender=raw['gender'].item();gender=gender.decode() if isinstance(gender,bytes) else gender
        base,dirs,_=load_body_geometry(str((Path(args.body_model_dir)/gender/'model.npz').resolve()))
        rest=base+np.einsum('jck,k->jc',dirs,raw['betas'])
        rotations=smpl_forward_rotations(raw['poses'])
        source=np.empty((len(rotations),22,3));source[:,0]=raw['trans']+rest[0]
        for j,parent in enumerate(SMPL_PARENTS[1:],1):
            source[:,j]=source[:,parent]+np.einsum('tij,j->ti',rotations[:,parent],rest[j]-rest[parent])
        source=source@(AXES@WORLD_TO_YUP).T
        # Compare vertical displacement: grounding/heading may change constants, not motion.
        source_span=float(np.ptp(source[:,0,2])*r['report']['scale'])
        target_span=float(np.ptp(pos[:,0,2]))
        rows.append(dict(file=str(path),source_sha256=file_hash(path),**r['report'],
            source_scaled_pelvis_vertical_range_m=source_span,target_pelvis_vertical_range_m=target_span,
            median_head_above_pelvis_m=float(np.median(pos[:,6,2]-pos[:,0,2])),
            pelvis_height_range_m=[float(pos[:,0,2].min()),float(pos[:,0,2].max())],
            vertical_range_error_m=abs(target_span-source_span)))
        if 'Walking' in path.name and len(panels)<3:
            panels.append([pos[:120]]);titles.append([str(path.relative_to(args.input_dir))])
    (out/'metrics.json').write_text(json.dumps(rows,indent=2)+'\n')
    if panels:render_comparison(panels,titles,ckpt['parents'],out/'canonical_walking.gif',30,'SMPL-H v2: actual shaped rest skeleton + corrected world axes')
    summary=dict(clips=len(rows),max_vertical_range_error_m=max(r['vertical_range_error_m'] for r in rows),
        checkpoint_sha256=file_hash(args.checkpoint))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))

if __name__=='__main__':main()
