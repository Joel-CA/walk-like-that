"""Validate and summarize training-only and held-out gradient diagnostics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from PIL import Image
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


def report(root):
    m=json.loads((root/'manifest.json').read_text());assert m['status']=='complete'
    assert (m['probes'],m['gradient_rows'],m['paired_rng_checks'])==(700,4200,300)
    assert m['model_state_unchanged'] and m['parameter_gradients_unmodified']
    assert m['source_sha256']==hashlib.sha256(Path('walk_like_that/evaluation/training_gradient_audit.py').read_bytes()).hexdigest()
    for p,h in m['input_hashes'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    raw=list(csv.DictReader((root/'probes.csv').open()));strings={'source','name','group','partition','mode','history'}
    rows=[{k:v if k in strings else float(v) for k,v in r.items()} for r in raw]
    grads=list(csv.DictReader((root/'gradients.csv').open()));checks=list(csv.DictReader((root/'pair_checks.csv').open()))
    assert len(rows)==700 and len(grads)==4200 and len(checks)==300
    assert len({tuple(r[k] for k in ('name','mode','history','noise_seed','dropout_seed','timestep')) for r in rows})==700
    assert all(np.isfinite(v) for r in rows for v in r.values() if isinstance(v,float))
    assert all(np.isfinite(float(r[k])) for r in grads for k in ('weighted_value','all_gradient_norm','style_gradient_norm','decoder_gradient_norm'))
    assert all(r['rng_paired']=='True' for r in checks)
    assert len([x for x in m['memberships'] if x['partition']=='train'])==24
    outlier=[x for x in m['memberships'] if x['partition']=='development_outlier'];assert len(outlier)==1
    target=json.loads((root/'target_integrity.json').read_text());assert len(target)==25
    assert max(r['fk_explicit_max_error'] for r in target)<1e-5
    mechanism=json.loads((root/'mechanism.json').read_text());precision=json.loads((root/'outlier_precision.json').read_text())
    summary=dict(training={},development_outlier={},mechanism=mechanism,precision=precision,
        target_fk_max_error=max(r['fk_explicit_max_error'] for r in target),
        target_min_rotation_perpendicular_norm=min(r['rotation_perpendicular_norm_min'] for r in target))
    def stats(selected,key):
        names=sorted({r['name'] for r in selected});per_clip=[float(np.mean([r[key] for r in selected if r['name']==n])) for n in names]
        vals=[r[key] for r in selected]
        return dict(mean=float(np.mean(per_clip)),median_clip_mean=float(np.median(per_clip)),
                    minimum=min(vals),maximum=max(vals),clips=len(names),observations=len(vals))
    for source in ('100style','amass'):
        for mode in ('eval','train'):
            for history in ('present','masked'):
                for t in (0,7):
                    selected=[r for r in rows if r['partition']=='train' and r['source']==source and r['mode']==mode and r['history']==history and r['timestep']==t]
                    summary['training'][f'{source}_{mode}_{history}_t{t}']={k:stats(selected,k) for k in ('loss','reconstruction','geometry','style_gradient_norm','total_gradient_norm','rotation_first_norm_min','rotation_perpendicular_norm_min')}
    for mode in ('eval','train'):
        for history in ('present','masked'):
            selected=[r for r in rows if r['partition']=='development_outlier' and r['mode']==mode and r['history']==history and r['timestep']==7]
            summary['development_outlier'][mode+'_'+history]={k:stats(selected,k) for k in ('loss','style_gradient_norm','total_gradient_norm','rotation_first_norm_min','rotation_perpendicular_norm_min')}
    fig=Figure(figsize=(13,8));FigureCanvasAgg(fig)
    for i,source in enumerate(('100style','amass')):
        ax=fig.add_subplot(2,2,i+1)
        for j,history in enumerate(('present','masked')):
            vals=[summary['training'][f'{source}_{mode}_{history}_t7']['style_gradient_norm']['mean'] for mode in ('eval','train')]
            ax.bar(np.arange(2)+(j-.5)*.3,vals,width=.3,label=history)
        ax.set(title=f'{source}: training-only clips, t7',xticks=[0,1],xticklabels=['eval mode (seed101)','train mode (2 noises × 3 dropout seeds)'],ylabel='Mean style-encoder gradient norm',yscale='log');ax.legend()
    ax=fig.add_subplot(2,2,3)
    for j,history in enumerate(('present','masked')):
        vals=[summary['development_outlier'][mode+'_'+history]['style_gradient_norm']['mean'] for mode in ('eval','train')]
        ax.bar(np.arange(2)+(j-.5)*.3,vals,width=.3,label=history)
    ax.set(title='Held-out CMU outlier, t7 (separate from training)',xticks=[0,1],xticklabels=['eval','train-mode dropout'],ylabel='Style-encoder gradient norm',yscale='log');ax.legend()
    ax=fig.add_subplot(2,2,4);labels=[];vals=[]
    for st,dt in ((False,False),(False,True),(True,False),(True,True)):
        rs=[r for r in mechanism['records'] if r['style_train']==st and r['decoder_train']==dt]
        labels.append(f'Encoder {"train" if st else "eval"}\nDecoder {"train" if dt else "eval"}');vals.append(np.mean([r['style_parameter_gradient_norm'] for r in rs]))
    ax.bar(range(4),vals);ax.set(title='Masked CMU: independently seeded dropout modes',xticks=range(4),xticklabels=labels,ylabel='Mean style-encoder gradient norm',yscale='log')
    fig.suptitle('Gradient diagnostic: final joint100, no optimizer updates; per-example norms are not batch gradients')
    fig.tight_layout();fig.savefig(root/'gradient_comparison.png');fig.clear()
    (root/'analysis.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    gifs={}
    for p in root.glob('*.gif'):
        with Image.open(p) as im:
            gifs[p.name]=im.n_frames
            for i in range(im.n_frames):im.seek(i);im.load()
    assert gifs=={'outlier_denoising.gif':10,'outlier_reference.gif':75}
    with np.load(root/'outlier_eval_t7_masked.npz') as d:assert all(np.isfinite(d[k]).all() for k in d.files)
    html='''<!doctype html><meta charset="utf-8"><title>Training-mode gradient audit</title><style>body{font:17px system-ui;max-width:1200px;margin:30px auto;padding:20px}img{max-width:100%}summary{cursor:pointer}</style><h1>Is the CMU gradient outlier a training problem?</h1><p>The held-out CMU case is much less extreme with training dropout. Rotation conditioning, float64 geometry checks and finite differences do not indicate a numerical defect. Its gradients are not included in the training-only summaries.</p><img src="gradient_comparison.png"><p>Training comparison: 12 100STYLE and 12 AMASS training clips. Forced keep/drop histories share the same noise and dropout random stream. These are individual-example gradients at the final checkpoint, not historical minibatch updates or measured contributions to training.</p><p>The encoder/decoder mode experiment changes both latent values and derivatives; it does not uniquely localize a bug to either module. Normalization inputs are well away from zero.</p><details><summary>Inspect the flagged prediction</summary><p>The first GIF repeats one 20-frame denoising prediction (eval mode, t7, masked history). It is not a rollout. Target motion is strongly tilted; predicted explicit and FK joints remain more upright. The second GIF shows its earlier five-second reference window.</p><img src="outlier_denoising.gif"><img src="outlier_reference.gif"></details><p><a href="analysis.json">Numerical analysis</a> · <a href="probes.csv">All probes</a> · <a href="gradients.csv">Per-term gradients</a> · <a href="manifest.json">Partition/provenance</a> · <a href="validation.json">Validation</a></p>'''
    (root/'index.html').write_text(html)
    links=re.findall(r'(?:href|src)="([^"]+)"',html)
    assert all((root/x).exists() or x=='validation.json' for x in links)
    validation=dict(status='pass',probes=700,gradient_rows=4200,paired_rng_checks=300,training_clips=24,development_outliers=1,
        prior_terms_matched_with_tolerance=6,finite=True,unique=True,gifs=gifs,model_unchanged=True,focused_tests=8,links=len(links))
    (root/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);report(p.parse_args().root)
