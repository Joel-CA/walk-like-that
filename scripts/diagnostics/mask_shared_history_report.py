"""Validate and summarize the completed cross-checkpoint history probe."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from walk_like_that.data.motion_repr import MotionLayout
from walk_like_that.evaluation.style_blend_sweep import posture
from PIL import Image

ROOT=Path('runs/history_mask_pilot_v1_20261110/shared_history')

def main():
    m=json.loads((ROOT/'manifest.json').read_text())
    assert m['status']=='complete' and m['metric_rows']==1260 and m['exact_parent_replays']==9
    shared={}
    for name,digest in m['archive_sha256'].items():
        p=ROOT/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
        with np.load(p) as d:
            assert all(np.isfinite(d[k]).all() for k in d.files)
            if 'history' in d:
                prefix=next(n for n in m['checkpoints'] if name.startswith(n+'_'))
                key=name[len(prefix)+1:]
                fixed=tuple(d[k].copy() for k in ('history','trajectory','rng_before'))
                if key in shared:
                    assert all(np.array_equal(a,b) for a,b in zip(fixed,shared[key]))
                else:shared[key]=fixed
    assert len(m['archive_sha256'])==180
    analysis=json.loads((ROOT/'analysis.json').read_text())
    saved=torch.load('runs/joint_final_20261109/checkpoints/epoch_0100.pt',map_location='cpu',weights_only=False)
    names=saved['joint_names']; layout=MotionLayout(len(names))
    del saved
    contrasts={}
    for seed in (4021,4022):
        contrasts[str(seed)]={}
        for case in m['cases']:
            modes={}
            for mode in m['histories']+['autoregressive']:
                c,t=[analysis[f'seed{seed}_mask{mask}'][case][mode] for mask in ('015','030')]
                modes[mode]={k:100*(t[k]/c[k]-1) for k in ('response_50_to_70_cm','mean_max_slope','endpoint_span_cm')}
            # Same latent weight and trajectory/noise: change only the shared donor history.
            effect={}
            for mask in ('015','030'):
                values=[]
                for noise_seed in m['seeds']:
                    arrays=[]
                    for mode in ('parent_B0.55','parent_B0.85'):
                        with np.load(ROOT/f'seed{seed}_mask{mask}_{case}_{noise_seed}_{mode}.npz') as d:
                            f=torch.from_numpy(d['features'][m['weights'].index(.6)].copy())
                            arrays.append(posture(f,layout,names)[1])
                    values.append(float(np.linalg.norm(arrays[1]-arrays[0],axis=-1).mean()*100))
                effect[mask]=values
            modes['history_only_joint_trajectory_cm_at_60']=effect
            contrasts[str(seed)][case]=modes
    (ROOT/'contrasts.json').write_text(json.dumps(contrasts,indent=2)+'\n')
    frames={}
    for case in m['cases']:
        with Image.open(ROOT/f'{case}.gif') as im:
            frames[case]=im.n_frames
            for i in range(im.n_frames):im.seek(i);im.load()
    html=['<!doctype html><meta charset="utf-8"><title>Shared-history pilot diagnostic</title><style>body{font:16px sans-serif;max-width:1550px;margin:30px auto}img{max-width:100%}</style><h1>Shared-history versus autoregressive style response</h1><p>Rows1–3: identical parent histories, trajectory and diffusion noise across checkpoints; one20-frame prediction at3.4s. Row4: independent4-second rollouts, final2-second mean. Reference windows FW/SW/TR1; curves average three noise seeds. Each model encodes the same raw references. Different horizons: compare curve shapes, not absolute error. Sparse grid can miss sharp changes.</p><img src="curves.png"><h2>Autoregressive preview</h2><p>Rows: parent,4021/15%,4021/30%,4022/15%,4022/30%. Columns:50%,60%,70% Dinosaur. Final2seconds; noise seed2026.</p>']
    for case in m['cases']:html.append(f'<h3>{case}</h3><img src="{case}.gif">')
    (ROOT/'index.html').write_text('\n'.join(html))
    print(json.dumps(contrasts,indent=2));print('Verified archives:',len(m['archive_sha256']),'GIF frames:',frames)

if __name__=='__main__':main()
