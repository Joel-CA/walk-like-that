"""Summarize fixed-input and paired-history diagnostics, with effect units explicit."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from walk_like_that.data.motion_repr import MotionLayout
from walk_like_that.evaluation.style_blend_sweep import posture
from walk_like_that.evaluation.style_history_replay import replay as paired_sample
from walk_like_that.train_diffusion import load_checkpoint


def broad_history_probe(checkpoint, directory, output):
    """At 80%, test A-like versus B-like histories, not only nearby saturated histories."""
    model,diffusion,saved=load_checkpoint(checkpoint,'cpu');model.eval()
    rows=[]
    with torch.inference_mode():
        for case in ('FW','SW','TR1'):
            for seed in (2026,2027,2028):
                with np.load(directory/case/f'seed{seed}_B0.80_correction1.npz') as d:
                    record={key:torch.from_numpy(d[key][6].copy()) for key in
                            ('history','trajectory','latent','prediction','rng_before','rng_after')}
                record.update(style_weight=2.,past_weight=-1.)
                with np.load(directory/case/f'seed{seed}_center0.80_call06_paired.npz') as d:
                    latents=torch.from_numpy(d['latents'].copy());weights=d['weights'].copy()
                predictions=[];histories=[]
                for donor in (.55,.8,.85):
                    with np.load(directory/case/f'seed{seed}_B{donor:.2f}_correction1.npz') as d:
                        history=torch.from_numpy(d['history'][6].copy())
                    histories.append(history[0].numpy())
                    for w,z in zip(weights,latents):
                        pred=paired_sample(model,diffusion,record,history,z[None])
                        assert torch.isfinite(pred).all()
                        if donor==.8 and w==.8:assert torch.equal(pred,record['prediction'])
                        predictions.append(pred[0].numpy())
                        metrics={k:float(v.mean()) for k,v in posture(pred[0],model.layout,saved['joint_names'])[2].items()}
                        rows.append(dict(case=case,seed=seed,donor=donor,weight=float(w),**metrics))
                np.savez_compressed(output/f'{case}_seed{seed}_broad_history.npz',features=np.array(predictions),
                    histories=np.array(histories),donors=[.55,.8,.85],weights=weights,latents=latents.numpy(),
                    trajectory=record['trajectory'].numpy(),rng_before=record['rng_before'].numpy(),rng_after=record['rng_after'].numpy())
    with (output/'broad_history_metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return rows


def read_csv(path):
    return list(csv.DictReader(Path(path).open()))


def stats(values):
    return dict(mean=float(np.mean(values)), minimum=float(np.min(values)), maximum=float(np.max(values)))


def table_rows(rows, **query):
    return [r for r in rows if all(str(r[k]) == str(v) for k, v in query.items())]


def value(rows, key='wrist_separation_m', **query):
    found = table_rows(rows, **query)
    if len(found) != 1:
        raise ValueError(f'Expected one row, got {len(found)}: {query}')
    return float(found[0][key])


def report(decoder, replay, checkpoint, out):
    out.mkdir(parents=True, exist_ok=True)
    dm = json.loads((decoder/'manifest.json').read_text())
    rm = json.loads((replay/'manifest.json').read_text())
    assert dm['status'] == rm['status'] == 'complete'
    assert dm['checkpoint_sha256'] == rm['checkpoint_sha256']
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == dm['checkpoint_sha256']
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    layout = MotionLayout(len(saved['parents'])); names = saved['joint_names']
    drows = read_csv(decoder/'summary.csv'); rrows = read_csv(replay/'replay_metrics.csv')
    stage_rows = read_csv(replay/'rollout_stage_metrics.csv')
    first_checks = read_csv(decoder/'first_chunk_checks.csv')
    checks = read_csv(replay/'coordinate_overlap_checks.csv')
    exact = read_csv(replay/'paired_replay_checks.csv')
    summary = dict(checkpoint_sha256=dm['checkpoint_sha256'], decoder={}, history_effects=[], correction={},
        verification=dict(first_chunk_max_error=max(float(r['first_chunk_max_feature_difference']) for r in first_checks),
            exact_replay_max_error=max(float(r['exact_replay_max_error']) for r in exact),
            coordinate_overlap_maxima={k:max(float(r[k]) for r in checks) for k in
                ('roundtrip_error','committed_error','outside_overlap_error','anchor_error','trajectory_error')},
            paired_predictions=rm['paired_predictions'], exact_replays=len(exact), rollout_calls=len(checks)))
    broad=broad_history_probe(checkpoint,replay,out)
    summary['verification'].update(broad_history_predictions=len(broad), broad_exact_replays=9)
    summary['inputs_sha256'] = {str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
        (decoder/'manifest.json',decoder/'summary.csv',replay/'manifest.json',replay/'replay_metrics.csv',
         replay/'rollout_stage_metrics.csv',Path('runs/style_decoder_probe_20261029/summary.csv'))}
    summary['broad_history_80']={}
    broad_fig=Figure(figsize=(14,4));FigureCanvasAgg(broad_fig)
    for col,case in enumerate(('FW','SW','TR1')):
        ax=broad_fig.add_subplot(1,3,col+1);summary['broad_history_80'][case]={}
        for donor in (.55,.8,.85):
            groups=[[value(broad,case=case,donor=donor,weight=w,seed=s) for s in rm['seeds']] for w in (.75,.8,.85)]
            line,=ax.plot([.75,.8,.85],np.mean(groups,axis=1),marker='.',label=f'history from {donor:.0%} rollout')
            ax.fill_between([.75,.8,.85],np.min(groups,axis=1),np.max(groups,axis=1),color=line.get_color(),alpha=.1)
            summary['broad_history_80'][case][str(donor)]=stats(groups[1])
        ax.set(title=case,xlabel='Replayed Dinosaur weight',ylabel='Predicted wrist spacing (m)');ax.legend(fontsize=7);ax.grid(alpha=.2)
    broad_fig.suptitle('Same 80% rollout trajectory/noise at 3.4s; substitute A-like or B-like generated histories')
    broad_fig.tight_layout();broad_fig.savefig(out/'broad_history_80.png');broad_fig.clear()
    fig = Figure(figsize=(14, 4)); FigureCanvasAgg(fig)
    old_rows = read_csv('runs/style_decoder_probe_20261029/summary.csv')
    correction_rows = []
    for column, case in enumerate(('FW', 'SW', 'TR1')):
        ax = fig.add_subplot(1, 3, column+1)
        summary['decoder'][case] = {}
        for source, rows in [('100STYLE only', old_rows), ('Joint100', drows)]:
            for stage, suffix in [('diffusion_chain', 'fixed history'), ('rollout_late', 'late rollout')]:
                weights = sorted({float(r['weight']) for r in rows if r['case']==case and r['stage']==stage})
                groups = [[value(rows, case=case, seed=s, stage=stage, weight=w) for s in rm['seeds']] for w in weights]
                line, = ax.plot(weights, np.mean(groups, axis=1), marker='.', label=source+': '+suffix)
                ax.fill_between(weights, np.min(groups, axis=1), np.max(groups, axis=1), color=line.get_color(), alpha=.1)
                if source == 'Joint100':
                    summary['decoder'][case][stage] = {str(w):stats(v) for w,v in zip(weights,groups)}
        ax.set(title=case, xlabel='Dinosaur latent weight', ylabel='Mean wrist spacing (m)'); ax.grid(alpha=.2)
        if column == 0: ax.legend(fontsize=7)
        effect_fig = Figure(figsize=(13, 7)); FigureCanvasAgg(effect_fig)
        for col, triplet in enumerate(rm['triplets']):
            lo, center, hi = triplet
            calls = sorted({int(r['call']) for r in rrows if r['case']==case and float(r['center'])==center})
            last = calls[-1]
            ax2 = effect_fig.add_subplot(2, 3, col+1)
            tags = [f'generated_B{w:.2f}' for w in triplet]+['fixed_neutral', 'recorded_neutral']
            for tag in tags:
                groups = [[value(rrows,case=case,center=center,call=last,history=tag,weight=w,seed=s)
                           for s in rm['seeds']] for w in triplet]
                line, = ax2.plot(triplet, np.mean(groups,axis=1), marker='.', label=tag)
                ax2.fill_between(triplet,np.min(groups,axis=1),np.max(groups,axis=1),color=line.get_color(),alpha=.1)
            ax2.set(title=f'Fixed call conditions from {center:.0%} rollout, t=3.4s',
                    xlabel='Replayed Dinosaur weight',ylabel='Predicted wrist spacing (m)'); ax2.grid(alpha=.2)
            if col == 0: ax2.legend(fontsize=6)
            ax3 = effect_fig.add_subplot(2, 3, col+4)
            curves = {k:[] for k in ('history', 'latent_actual_history', 'latent_fixed_history')}
            for call in calls:
                effects = {k:[] for k in curves}
                for seed in rm['seeds']:
                    base = dict(case=case,center=center,call=call,seed=seed)
                    effects['history'].append(100*abs(value(rrows,**base,history=f'generated_B{hi:.2f}',weight=center)
                                                      -value(rrows,**base,history=f'generated_B{lo:.2f}',weight=center)))
                    for key,tag in [('latent_actual_history',f'generated_B{center:.2f}'),('latent_fixed_history','fixed_neutral')]:
                        effects[key].append(100*abs(value(rrows,**base,history=tag,weight=hi)-value(rrows,**base,history=tag,weight=lo)))
                for key, vals in effects.items():curves[key].append(np.mean(vals))
                if call==last:
                    summary['history_effects'].append(dict(case=case,center=center,call=call,
                        seconds=call*17/30,**{k+'_cm':stats(v) for k,v in effects.items()}))
            for key, vals in curves.items():ax3.plot(np.array(calls)*17/30, vals, label=key, marker='.')
            ax3.set(xlabel='Rollout call time (s)',ylabel='Paired absolute wrist change (cm)');ax3.grid(alpha=.2)
            if col==0:ax3.legend(fontsize=6)
        effect_fig.suptitle(f'{case}: history versus latent interventions | identical trajectory and diffusion RNG per cell')
        effect_fig.tight_layout();effect_fig.savefig(out/f'{case}_history_effects.png');effect_fig.clear()
        for seed in rm['seeds']:
            for weight in rm['weights']:
                for correction in (0,1):
                    with np.load(replay/case/f'seed{seed}_B{weight:.2f}_correction{correction}.npz') as data:
                        features=torch.from_numpy(data['features'][30:])
                    metrics={k:float(v.mean()) for k,v in posture(features,layout,names)[2].items()}
                    correction_rows.append(dict(case=case,seed=seed,weight=weight,correction=correction,**metrics))
    fig.tight_layout();fig.savefig(out/'old_vs_joint_response.png');fig.clear()
    fig=Figure(figsize=(14,4));FigureCanvasAgg(fig)
    for column,case in enumerate(('FW','SW','TR1')):
        ax=fig.add_subplot(1,3,column+1)
        summary['correction'][case]={}
        for correction in (0,1):
            groups=[[value(correction_rows,case=case,weight=w,correction=correction,seed=s) for s in rm['seeds']]
                    for w in rm['weights']]
            line,=ax.plot(rm['weights'],np.mean(groups,axis=1),marker='.',label=f'correction {"on" if correction else "off"}')
            ax.fill_between(rm['weights'],np.min(groups,axis=1),np.max(groups,axis=1),color=line.get_color(),alpha=.1)
            summary['correction'][case][str(correction)]={str(w):stats(v) for w,v in zip(rm['weights'],groups)}
        ax.set(title=case,xlabel='Dinosaur weight',ylabel='Wrist spacing, seconds 1–4 (m)');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'correction_control.png');fig.clear()
    summary['maximum_overlap_mean_wrist_change_cm'] = max(
        100*abs(float(r['wrist_separation_m'])-value(stage_rows,case=r['case'],seed=r['seed'],weight=r['weight'],
                                                   correction=r['correction'],call=r['call'],stage='world'))
        for r in stage_rows if r['stage']=='blended')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (out/'correction_metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(correction_rows[0]));w.writeheader();w.writerows(correction_rows)
    import os
    decoder_link=os.path.relpath(decoder,out);replay_link=os.path.relpath(replay,out)
    page='''<!doctype html><meta charset="utf-8"><title>Joint100 blend debugging</title>
<style>body{font:17px system-ui;max-width:1300px;margin:30px auto;padding:0 18px;background:#f5f6f8}section{background:white;padding:20px;margin:20px 0;border-radius:12px}img{max-width:100%}summary{cursor:pointer}</style>
<h1>Joint epoch100: where does style blending become abrupt?</h1>
<p>Aeroplane → Dinosaur. Three reference clips (FW/SW/TR1), three noise seeds, fixed 0.8 m/s command and +2/−1 attention. Production defaults unchanged.</p>
<p>These are conditional-response diagnostics, not perceptual blend percentages or a memorization test. Bands show the range across three seeds, not confidence intervals.</p>
<p><a href="summary.json">Numerical summary</a> · <a href="correction_metrics.csv">Correction control measurements</a></p>
<section><h2>Fixed history versus autoregressive motion</h2><img src="old_vs_joint_response.png"><p>Fixed-history predictions average20 future frames; later rollout averages seconds1–4. Compare response shape, not identical-horizon reconstruction quality.</p></section>
<section><h2>Velocity correction control</h2><img src="correction_control.png"><p>Separate full rollouts with identical initial history, latent and random stream. Disabling correction is a diagnostic, not a proposed demo default.</p></section>'''
    page+='<section><h2>At 80%: substitute an A-like history</h2><img src="broad_history_80.png"><p>Use histories from 55%, 80% and 85% rollouts at the same time. Unlike the nearby-weight control, this deliberately introduces an A-like history into the 80% prediction. No modified predictions are fed back.</p></section>'
    for case in ('FW','SW','TR1'):
        page+=f'<section><h2>{case}: controlled histories</h2><img src="{case}_history_effects.png"><p>Top: vary latent while each line fixes history, trajectory and noise. Bottom: vary history alone versus latent alone. Replayed predictions are not fed back into subsequent motion.</p><details><summary>Fixed-input curves and original rollout sweep GIF</summary><img src="{decoder_link}/{case}/response_curves.png"><img src="{decoder_link}/{case}/rollout_grid.gif"></details>'
        for triplet in rm['triplets']:
            center=triplet[1]
            page+=f'<details><summary>Correction on/off animation near {center:.0%} Dinosaur</summary><img src="{replay_link}/{case}/correction_{center:.2f}.gif"></details>'
        page+='</section>'
    (out/'index.html').write_text(page)
    print('Report:',out/'index.html')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('decoder','replay','checkpoint','output'):p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args();torch.set_num_threads(2);report(a.decoder,a.replay,a.checkpoint,a.output)
