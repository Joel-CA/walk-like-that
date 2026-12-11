"""Validate and summarize the bounded history-mask and objective diagnostic."""
import argparse
import csv
import json
from pathlib import Path
import hashlib

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


def generate(root):
    manifest=json.loads((root/'manifest.json').read_text())
    assert manifest['status']=='complete'
    rows=list(csv.DictReader((root/'probes.csv').open()))
    grads=list(csv.DictReader((root/'gradients.csv').open()))
    assert len(rows)==22*2*8*4 and len(grads)==22*2*2*6
    assert len({(r['name'],r['seed'],r['timestep'],r['history'],r['reference']) for r in rows})==len(rows)
    terms=['reconstruction','velocity','geometry','consistency','foot']
    for r in rows:
        for k in ['loss','contact_fraction']+terms:assert np.isfinite(float(r[k]))
        assert np.isclose(float(r['loss']),sum(float(r['weighted_'+k]) for k in terms),atol=1e-6)
    for r in grads:
        for k in ('weighted_value','all_gradient_norm','style_gradient_norm','decoder_gradient_norm'):
            assert np.isfinite(float(r[k])) and float(r[k])>=0
    assert manifest['source_sha256']==hashlib.sha256(Path('walk_like_that/evaluation/conditioning_audit.py').read_bytes()).hexdigest()
    for p,h in manifest['input_hashes'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    result=dict(masking=manifest['masking'],sources={})
    def mean(rs,key):return float(np.mean([float(r[key]) for r in rs]))
    for source in ('100style','amass'):
        sr=[r for r in rows if r['source']==source];data=dict(timesteps={},loss_balance={},gradients={})
        for t in range(8):
            data['timesteps'][str(t)]={h+'_'+ref:mean([r for r in sr if r['timestep']==str(t) and r['history']==h and r['reference']==ref],'reconstruction')
                for h in ('present','masked') for ref in ('matched','swapped')}
        for history in ('present','masked'):
            rs=[r for r in sr if r['history']==history and r['reference']=='matched']
            data['loss_balance'][history]={k:mean(rs,k) for k in ['loss','contact_fraction']+['weighted_'+t for t in terms]}
            for t in (0,7):
                data['gradients'][f'{history}_t{t}']={term:{k:mean([r for r in grads if r['source']==source and r['history']==history and r['timestep']==str(t) and r['term']==term],k)
                    for k in ('weighted_value','all_gradient_norm','style_gradient_norm','decoder_gradient_norm')} for term in terms+['loss']}
        data['gradient_distributions_t7']={}
        for history in ('present','masked'):
            rs=[r for r in grads if r['source']==source and r['history']==history and r['timestep']=='7' and r['term']=='loss']
            vals=[float(r['style_gradient_norm']) for r in rs]
            peak=max(rs,key=lambda r:float(r['style_gradient_norm']))
            data['gradient_distributions_t7'][history]=dict(mean=float(np.mean(vals)),median=float(np.median(vals)),
                maximum=max(vals),maximum_clip=peak['name'],maximum_share_of_norm_sum=max(vals)/sum(vals))
        a,b=data['loss_balance']['present'],data['loss_balance']['masked']
        data['expected_15pct_mask_loss']=.85*a['loss']+.15*b['loss']
        data['masked_share_of_expected_loss']=.15*b['loss']/data['expected_15pct_mask_loss']
        result['sources'][source]=data
    fig=Figure(figsize=(12,8));FigureCanvasAgg(fig)
    for col,source in enumerate(('100style','amass')):
        s=result['sources'][source];ax=fig.add_subplot(2,2,col+1)
        for h in ('present','masked'):
            for ref in ('matched','swapped'):
                key=h+'_'+ref;ax.plot(range(8),[s['timesteps'][str(t)][key] for t in range(8)],label=key,marker='.')
        ax.set(title=source+' denoising MSE',xlabel='Diffusion timestep (higher = noisier)',ylabel='Feature MSE',yscale='log');ax.grid(alpha=.2);ax.legend(fontsize=8)
        ax=fig.add_subplot(2,2,col+3);x=np.arange(len(terms))
        for j,h in enumerate(('present','masked')):
            ax.bar(x+(j-.5)*.36,[s['gradients'][h+'_t7'][term]['style_gradient_norm'] for term in terms],width=.36,label=h)
        ax.set(title=source+' style-encoder gradient norms, t7',xticks=x,xticklabels=terms,yscale='log',ylabel='Mean per-clip weighted gradient norm');ax.tick_params(axis='x',rotation=20);ax.legend()
    fig.suptitle('Joint100 conditioning audit: held-out development subset, eval-mode diagnostics')
    fig.tight_layout();fig.savefig(root/'conditioning.png');fig.clear()
    (root/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    (root/'validation.json').write_text(json.dumps(dict(status='pass',probes=len(rows),gradient_rows=len(grads),finite=True,weighted_sums=True,unique_probes=True),indent=2)+'\n')
    html='''<!doctype html><meta charset="utf-8"><title>History masking and loss audit</title><style>body{font:17px system-ui;max-width:1100px;margin:30px auto;padding:20px}img{width:100%}td,th{padding:9px;text-align:right}</style><h1>History masking and weighted losses</h1><p>Final joint epoch100; 12 100STYLE and 10 AMASS development clips, two noise seeds and all eight timesteps. Predictions share noise, trajectory and reference within each history pair. Matched and swapped reference probes test sensitivity, not desired-style accuracy.</p><img src="conditioning.png"><p>Gradients are fresh deterministic evaluation-mode measurements at training attention biases (0,0), before clipping. They are not recorded training updates; per-term norms do not add. Each source's gradient means cover all selected clips at seed101. AMASS has a large masked-gradient outlier (CMU/43/43_03); see numerical analysis for medians and maxima.</p><h2>Highest-noise timestep (t7)</h2><table><tr><th>Dataset</th><th>History + matched style</th><th>No history + matched style</th><th>History + swapped style</th><th>No history + swapped style</th></tr>'''
    for source,s in result['sources'].items():
        t=s['timesteps']['7'];html+='<tr><th>'+source+'</th>'+''.join(f'<td>{t[k]:.6f}</td>' for k in ('present_matched','masked_matched','present_swapped','masked_swapped'))+'</tr>'
    html+='''</table><p>This measures reconstruction against the original target. Swapping style can intentionally move away from that target; higher error alone is not a defect. These are development diagnostics, not rollout, interpolation, or paper benchmark scores.</p><p><a href="analysis.json">Numerical analysis</a> · <a href="probes.csv">Per-clip losses</a> · <a href="gradients.csv">Per-clip gradients</a> · <a href="manifest.json">Inputs/provenance</a> · <a href="../joint_history_components_20261109/index.html">Previous component diagnostic</a></p>'''
    (root/'index.html').write_text(html)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);generate(p.parse_args().root)
