"""Validate dense probe outputs and compare transition locations and widths."""
import json
from pathlib import Path
import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image
from mask_dense_probe import ROOT,OUT,NAMES,WEIGHTS,sha
from walk_like_that.data.motion_repr import MotionLayout
from walk_like_that.evaluation.style_blend_sweep import posture,save_csv
from walk_like_that.evaluation.style_transition_width import transition_metrics
from walk_like_that.evaluation.training_preview import render_comparison


def main():
    saved=torch.load('runs/joint_final_20261109/checkpoints/epoch_0100.pt',map_location='cpu',weights_only=False)
    layout=MotionLayout(len(saved['joint_names']))
    summary={};manifests={};rows=[]
    for name in NAMES:
        folder=OUT/name;m=json.loads((folder/'manifest.json').read_text());manifests[name]=m
        assert m['status']=='complete' and m['weights']==WEIGHTS
        assert m['new_predictions']==576 and m['reused_predictions']==252
        assert len(m['exact_reuse_controls'])==36 and all(r['error']==0 for r in m['exact_reuse_controls'])
        raw=json.loads((folder/'analysis.json').read_text());assert len(raw)==36
        for r in raw:
            file=f"{r['case']}_{r['seed']}_{r['mode']}.npz"
            assert sha(folder/file)==m['archive_sha256'][file]
            with np.load(folder/file) as d:
                assert all(np.isfinite(d[k]).all() for k in d.files)
                assert np.array_equal(d['weights'],WEIGHTS)
                f=torch.from_numpy(d['features'].copy())
                poses=np.array([posture(p[-60:] if r['mode']=='autoregressive' else p,layout,saved['joint_names'])[1].mean(0) for p in f])
                axis=poses[-1]-poses[0];curve=((poses-poses[0])*axis).sum((1,2))/(axis*axis).sum()
                assert np.allclose(curve,r['projection'],atol=1e-6)
                calculated=transition_metrics(WEIGHTS,curve)
                assert calculated['width_10_90']==r['width_10_90']
            cross=r['crossings']['0.5'];width=r['width_10_90']
            rows.append(dict(checkpoint=name,case=r['case'],seed=r['seed'],mode=r['mode'],midpoint=cross['upward_brackets'][0]['estimate'] if cross['status']=='unique' else None,width=width['estimate'] if width else None,width_lower=width['lower'] if width else None,width_upper=width['upper'] if width else None,max_slope=r['max_sampled_slope'],negative_variation=r['negative_variation'],endpoint_span_cm=r['endpoint_span_cm']))
        summary[name]=raw
    save_csv(OUT/'transition_metrics.csv',rows)
    paired=[]
    for seed in (4021,4022):
        for case in ('FW','SW','TR1'):
            for mode in manifests[NAMES[0]]['modes']:
                for noise in (2026,2027,2028):
                    c,t=[next(r for r in rows if r['checkpoint']==f'seed{seed}_mask{mask}' and r['case']==case and r['mode']==mode and r['seed']==noise) for mask in ('015','030')]
                    paired.append(dict(seed=seed,case=case,mode=mode,noise_seed=noise,
                        midpoint_delta_pp=100*(t['midpoint']-c['midpoint']) if t['midpoint'] is not None and c['midpoint'] is not None else None,
                        width_delta_pp=100*(t['width']-c['width']) if t['width'] is not None and c['width'] is not None else None,
                        width_change_resolved=(t['width_lower']>c['width_upper']+1e-9 or t['width_upper']<c['width_lower']-1e-9) if t['width'] is not None and c['width'] is not None else None,
                        max_slope_percent_change=100*(t['max_slope']/c['max_slope']-1),endpoint_span_ratio=t['endpoint_span_cm']/c['endpoint_span_cm']))
    result=dict(manifests=manifests,rows=rows,paired=paired,curves=summary,analysis_sources={str(p):sha(p) for p in (Path(__file__),Path('walk_like_that/evaluation/style_transition_width.py'),Path('experiments/reproduction/MASK_DENSE_PROTOCOL_20261110.md'))})
    (OUT/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    fig=Figure(figsize=(16,11));FigureCanvasAgg(fig)
    for i,mode in enumerate(manifests[NAMES[0]]['modes']):
        for j,case in enumerate(('FW','SW','TR1')):
            ax=fig.add_subplot(4,3,i*3+j+1)
            for name in NAMES:
                ys=np.array([r['projection'] for r in summary[name] if r['case']==case and r['mode']==mode])
                ax.plot(WEIGHTS,np.mean(ys,0),'.-',label=name,markersize=3)
                ax.fill_between(WEIGHTS,ys.min(0),ys.max(0),alpha=.08)
            ax.set(xlim=(.4,.9),title=f'{case}: {mode}',xlabel='Dinosaur latent weight',ylabel='Endpoint pose projection');ax.grid(alpha=.2)
            for y in (.1,.5,.9):ax.axhline(y,color='grey',linestyle=':',linewidth=.5)
    fig.axes[0].legend(fontsize=6);fig.tight_layout();fig.savefig(OUT/'dense_curves.png',dpi=130)
    weights=(.55,.575,.6,.625,.65)
    for case in ('FW','SW','TR1'):
        pictures=[]
        for name in NAMES:
            with np.load(OUT/name/f'{case}_2026_autoregressive.npz') as d:
                pictures.append([layout.split(torch.from_numpy(d['features'][WEIGHTS.index(w)][-60:].copy()))[3].numpy() for w in weights])
        render_comparison(pictures,[[f'{n} / B{w:.1%}' for w in weights] for n in NAMES],saved['parents'],OUT/f'{case}.gif',30,f'{case}: dense transition; final 2s; seed2026')
        with Image.open(OUT/f'{case}.gif') as im:
            assert im.n_frames==30
            for i in range(im.n_frames):im.seek(i);im.load()
    html=['<!doctype html><meta charset="utf-8"><title>Dense style transition comparison</title><style>body{font:16px sans-serif;max-width:1600px;margin:30px auto}img{max-width:100%}table{border-collapse:collapse}td,th{padding:7px;border:1px solid #ccc}</style><h1>Dense conditional transitions</h1><p>40–90% Dinosaur, 2.5-percentage-point spacing. Bands span three noise seeds. Rows: shared Neutral/parent55%/parent85% history, then autoregressive. Three reference clips. Widths below use each noise seed before averaging; estimates inside brackets are linear interpolations, not measured sub-grid resolution.</p><img src="dense_curves.png"><h2>Autoregressive estimates</h2><table><tr><th>Checkpoint</th><th>Reference</th><th>50% crossing</th><th>10–90% width</th></tr>']
    for name in NAMES:
        for case in ('FW','SW','TR1'):
            rr=[r for r in rows if r['checkpoint']==name and r['case']==case and r['mode']=='autoregressive']
            mid='censored' if any(r['midpoint'] is None for r in rr) else f"{100*np.mean([r['midpoint'] for r in rr]):.2f}%"
            width='censored' if any(r['width'] is None for r in rr) else f"{100*np.mean([r['width'] for r in rr]):.2f} percentage points"
            html.append(f'<tr><td>{name}</td><td>{case}</td><td>{mid}</td><td>{width}</td></tr>')
    html.append('</table><h2>Motion previews</h2><p>Rows: parent,4021/15%,4021/30%,4022/15%,4022/30%. Columns55%,57.5%,60%,62.5%,65%. Same noise seed2026; final2seconds.</p>')
    for case in ('FW','SW','TR1'):html.append(f'<h3>{case}</h3><img src="{case}.gif">')
    (OUT/'index.html').write_text('\n'.join(html))
    print('Validated 180 archives, 180 exact reuse controls, 4140 predictions, three GIFs.')

if __name__=='__main__':main()
