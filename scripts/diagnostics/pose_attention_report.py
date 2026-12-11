"""Validate and summarize the paired pose-only attention experiment."""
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
    manifest=json.loads((root/'manifest.json').read_text());assert manifest['status']=='complete'
    assert manifest['scored_rollouts']==297 and manifest['exact_controls']==9
    assert hashlib.sha256(Path('walk_like_that/evaluation/pose_attention_ablation.py').read_bytes()).hexdigest()==manifest['source_sha256']
    raw=list(csv.DictReader((root/'metrics.csv').open()));rows=[]
    strings={'case','kind','history','toe_status'}
    for r in raw:
        row={k:(v if k in strings else float(v) if v!='' else None) for k,v in r.items()}
        assert all(np.isfinite(v) for v in row.values() if isinstance(v,float));rows.append(row)
    checks=list(csv.DictReader((root/'checks.csv').open()))
    assert len(rows)==len(checks)==297
    assert len({tuple(r[k] for k in ('case','seed','pose_bias','kind','weight','history')) for r in rows})==297
    for c in checks:
        assert c['attention_calls']==c['expected_calls'] and c['rng_paired']=='True' and c['finite']=='True'
    controls=list(csv.DictReader((root/'controls.csv').open()));assert len(controls)==9
    assert all(float(r['max_error'])==0 and r['rng_equal']=='True' for r in controls)
    gaps=list(csv.DictReader((root/'history_gaps.csv').open()));assert len(gaps)==27
    files=list(root.glob('*/*.npz'));assert len(files)==315
    for path in files:
        with np.load(path) as d:
            assert all(np.isfinite(d[k]).all() for k in d.files)
            assert np.allclose(np.linalg.norm(d['latent'],axis=-1),1,atol=1e-5)
            assert d['features'].shape==(240 if path.name.startswith('steering') else 120,348)
        if str(path.relative_to(root)) in manifest['archive_hashes']:
            assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['archive_hashes'][str(path.relative_to(root))]
    paired_rng={}
    for r in rows:
        path=root/r['case']/f"{r['kind']}_seed{int(r['seed'])}_pose{r['pose_bias']:g}_B{r['weight']:.2f}_{r['history']}.npz"
        key=tuple(r[k] for k in ('case','seed','kind','weight','history'))
        with np.load(path) as d:
            if key in paired_rng:assert np.array_equal(d['rng_after'],paired_rng[key])
            else:paired_rng[key]=d['rng_after'].copy()
    assert len(paired_rng)==99
    gif_frames={}
    for path in root.glob('*/*.gif'):
        with Image.open(path) as im:
            gif_frames[str(path.relative_to(root))]=im.n_frames
            for i in range(im.n_frames):im.seek(i);im.load()
    assert len(gif_frames)==6 and set(gif_frames.values())=={30}
    result={'cases':{},'interpretation':'Exploratory paired development diagnostics; continuity and toe sliding are kinematic proxies, not physical validity or paper scores.'}
    keys=('command_position_error_cm','command_yaw_error_deg','root_relative_accel_rms_m_s2','seam_step_p95_cm',
          'seam_accel_p95_m_s2','ankle_horizontal_speed_cm_frame')
    curve_rows=[]
    for case in [c['case'] for c in manifest['cases']]:
        variants={}
        for bias in manifest['pose_biases']:
            metrics={}
            for kind in ('grid','steering'):
                selected=[r for r in rows if r['case']==case and r['pose_bias']==bias and r['kind']==kind]
                metrics[kind]={k:float(np.mean([r[k] for r in selected])) for k in keys}
                count=sum(r['toe_contact_count'] for r in selected);candidates=sum(r['toe_candidate_count'] for r in selected)
                distance=sum(r['toe_displacement_sum_cm'] for r in selected)
                metrics[kind].update(toe_slide_cm_frame=distance/count if count else None,toe_contact_fraction=count/candidates,
                                    clips_without_contact=sum(r['toe_contact_count']==0 for r in selected),n=len(selected))
            curves=[];drifts=[];spans=[];slopes=[];deviations=[];own_slopes=[]
            for seed in manifest['seeds']:
                selected=sorted([r for r in rows if r['case']==case and r['pose_bias']==bias and r['kind']=='grid' and r['seed']==seed],key=lambda r:r['weight'])
                ws=np.array([r['weight'] for r in selected]);ys=np.array([r['endpoint_projection'] for r in selected]);curves.append(ys)
                own=(ys-ys[0])/(ys[-1]-ys[0]) if abs(ys[-1]-ys[0])>1e-8 else np.full_like(ys,np.nan)
                slopes.append(float(np.max(np.abs(np.diff(ys)/np.diff(ws)))))
                own_slopes.append(float(np.max(np.abs(np.diff(own)/np.diff(ws)))))
                deviations.append(float(np.mean(np.abs(own-ws))))
                ends=[];base_ends=[]
                for w in (0.,1.):
                    name=f'grid_seed{seed}_pose{bias:g}_B{w:.2f}_Neutral.npz'
                    with np.load(root/case/name) as d:ends.append(d['late_pose'].copy())
                    with np.load(root/case/f'grid_seed{seed}_pose-1_B{w:.2f}_Neutral.npz') as d:base_ends.append(d['late_pose'].copy())
                drifts.append(float(np.mean([np.linalg.norm(a-b,axis=-1).mean()*100 for a,b in zip(ends,base_ends)])))
                spans.append(float(np.linalg.norm(ends[1]-ends[0],axis=-1).mean()/np.linalg.norm(base_ends[1]-base_ends[0],axis=-1).mean()))
                for w,y,z in zip(ws,ys,own):curve_rows.append(dict(case=case,seed=seed,pose_bias=bias,weight=float(w),projection=float(y),own_projection=float(z)))
            gap=[float(r['late_history_gap_cm']) for r in gaps if r['case']==case and float(r['pose_bias'])==bias]
            metrics.update(curve_mean=np.mean(curves,axis=0).tolist(),curve_min=np.min(curves,axis=0).tolist(),curve_max=np.max(curves,axis=0).tolist(),
                max_slope_mean=float(np.mean(slopes)),own_max_slope_mean=float(np.mean(own_slopes)),own_linear_deviation_mean=float(np.mean(deviations)),
                endpoint_drift_cm=float(np.mean(drifts)),endpoint_span_ratio=float(np.mean(spans)),late_history_gap_cm=float(np.mean(gap)))
            variants[str(bias)]=metrics
        result['cases'][case]=variants
    (root/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with (root/'curves.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(curve_rows[0]));writer.writeheader();writer.writerows(curve_rows)
    fig=Figure(figsize=(14,8));FigureCanvasAgg(fig)
    for i,(case,variants) in enumerate(result['cases'].items()):
        ax=fig.add_subplot(2,3,i+1)
        for bias,v in variants.items():
            ax.plot(manifest['weights'],v['curve_mean'],marker='.',label='pose '+bias)
            ax.fill_between(manifest['weights'],v['curve_min'],v['curve_max'],alpha=.12)
        ax.plot([0,1],[0,1],'k:',label='linear guide');ax.set(title=case,xlabel='Style B latent weight',ylabel='Projection on baseline endpoint-pose axis');ax.grid(alpha=.2)
        if i==0:ax.legend(fontsize=8)
        ax=fig.add_subplot(2,3,i+4);names=['Command error','Seam step','Acceleration','Ankle speed','Toe slide'];x=np.arange(len(names))
        for j,bias in enumerate(('-1.5','-2.0')):
            b=variants['-1.0'];v=variants[bias]
            values=[v['steering'][k]/b['steering'][k] for k in
                ('command_position_error_cm','seam_step_p95_cm','root_relative_accel_rms_m_s2','ankle_horizontal_speed_cm_frame','toe_slide_cm_frame')]
            ax.bar(x+(j-.5)*.36,values,width=.36,label='pose '+bias)
        ax.axhline(1,color='k',ls=':');ax.set(title='Steering holds: ratio to baseline',ylabel='Ratio (lower is smaller)',xticks=x,xticklabels=names);ax.tick_params(axis='x',rotation=25);ax.legend(fontsize=8)
    fig.suptitle('Pose-only attention ablation | difference -1, style +2 | three paired seeds')
    fig.tight_layout();fig.savefig(root/'comparison.png');fig.clear()
    html='''<!doctype html><meta charset="utf-8"><title>Pose-only attention ablation</title><style>body{font:17px system-ui;max-width:1250px;margin:30px auto;padding:20px;background:#f5f6f8}section{background:white;margin:20px 0;padding:20px}img{max-width:100%}td,th{padding:8px;text-align:right}summary{cursor:pointer}</style><h1>Does weaker pose history improve blending?</h1><p>Final joint epoch100. Pose attention −1 (baseline), −1.5 and −2; motion differences stay −1, style stays +2. Three style pairs and three seeds. This is an inference-only diagnostic; demo defaults are unchanged.</p><img src="comparison.png"><p>Upper plots: mean and seed range of the final-two-second mean-pose projection. It is a posture diagnostic, not style probability or accuracy. The dotted line is a visual guide, not a paper target. Lower plots: paired steering-hold metrics relative to baseline; reducing history gaps alone is insufficient if steering or continuity deteriorates.</p><p><a href="analysis.json">Numerical summary</a> · <a href="metrics.csv">All rollout metrics</a> · <a href="manifest.json">Protocol and provenance</a> · <a href="validation.json">Validation</a></p>'''
    for case,variants in result['cases'].items():
        html+=f'<section><h2>{case}</h2><table><tr><th>Pose bias</th><th>History gap (cm)</th><th>Steering position error (cm)</th><th>Seam step p95 (cm)</th><th>Endpoint drift (cm)</th></tr>'
        for bias,v in variants.items():html+=f"<tr><th>{bias}</th><td>{v['late_history_gap_cm']:.3f}</td><td>{v['steering']['command_position_error_cm']:.2f}</td><td>{v['steering']['seam_step_p95_cm']:.2f}</td><td>{v['endpoint_drift_cm']:.2f}</td></tr>"
        html+=f'''</table><details><summary>Independent blend weights: 25%, 60%, 80% B</summary><p>Rows: pose bias −1 / −1.5 / −2. Columns: blend weight. Seed2026, final 2s of each independent 4s rollout. All begin from Neutral history.</p><img src="{case}/grid.gif"></details><details><summary>Steering after endpoint A versus endpoint B history</summary><p>Rows: pose bias. Columns: initial A/B histories from shared baseline warmups. Fixed 60% B latent, seed2026, final 2s of 8s steering holds. These last seconds command slower forward and sideways movement; full command schedule is in the manifest.</p><img src="{case}/steering.gif"></details></section>'''
    html+='''<p>Toe sliding uses a 2cm joint-centre height threshold and includes contact coverage in the data; it is not the paper's heel metric. Acceleration and seam displacement are kinematic proxies, not physics stability. Rollout trajectories evolve under each variant, although commands, seeds, reference clips and starting states are paired.</p>'''
    (root/'index.html').write_text(html)
    links=re.findall(r'(?:href|src)="([^"]+)"',html)
    assert all((root/x).exists() or x=='validation.json' for x in links)
    validation=dict(status='pass',scored_rollouts=297,warmups=18,archives=315,exact_baseline_controls=9,
                    paired_rng_and_attention_checks=297,gif_frames=gif_frames,finite=True,unique_rows=True,links=len(links))
    (root/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);report(p.parse_args().root)
