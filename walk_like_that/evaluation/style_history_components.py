"""Factorial pose-history versus motion-difference replay, without retraining."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from ..train_diffusion import load_checkpoint
from ..data.motion_repr import motion_differences, heading
from .style_history_replay import replay, metric
from .style_blend_sweep import save_csv
from .training_preview import render_comparison


@contextmanager
def independent_differences(model, pose_history, difference_history):
    """Replace only the difference projection input; verify both conditioning paths."""
    if model.training or pose_history.device.type != 'cpu':
        raise ValueError('Component replay requires CPU eval mode')
    expected_pose = pose_history/model.scale
    delta = motion_differences(difference_history, model.layout)/model.scale
    counts = dict(pose=0, difference=0)

    def pose_check(module, args):
        if not torch.equal(args[0], expected_pose):
            raise ValueError('Unexpected pose projection input')
        counts['pose'] += 1

    def replace_delta(module, args):
        if args[0].shape != delta.shape:
            raise ValueError('Unexpected difference projection shape')
        counts['difference'] += 1
        return (delta,)

    a = model.past.register_forward_pre_hook(pose_check)
    b = model.difference.register_forward_pre_hook(replace_delta)
    try:
        yield counts
    finally:
        a.remove(); b.remove()


def effects(values):
    """Signed factorial effects; averaged contributions sum to the total contrast."""
    aa, ba, ab, bb = (values[k] for k in ('AA','BA','AB','BB'))
    pose_a, pose_b = ba-aa, bb-ab
    delta_a, delta_b = ab-aa, bb-ba
    return dict(total=bb-aa, pose_with_A_differences=pose_a, pose_with_B_differences=pose_b,
                differences_with_A_pose=delta_a, differences_with_B_pose=delta_b,
                pose_average=(pose_a+pose_b)/2, difference_average=(delta_a+delta_b)/2,
                interaction=bb-ba-ab+aa)


def load_record(path, call):
    with np.load(path) as d:
        record = {k:torch.from_numpy(d[k][call].copy()) for k in
                  ('history','trajectory','latent','prediction','rng_before','rng_after')}
    record.update(style_weight=2.,past_weight=-1.)
    return record


def run(checkpoint, captured, output):
    torch.set_num_threads(2)
    output.mkdir(parents=True,exist_ok=False)
    previous = json.loads((captured/'manifest.json').read_text())
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if previous['status'] != 'complete' or previous['checkpoint_sha256'] != digest:
        raise ValueError('Captured rollout/checkpoint identity mismatch')
    model,diffusion,saved = load_checkpoint(checkpoint,'cpu'); model.eval()
    rows=[]; contrasts=[]; checks=[]; source_hashes={}; images={}
    manifest=dict(status='running',checkpoint_sha256=digest,epoch=saved['epoch']+1,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        capture_manifest_sha256=hashlib.sha256((captured/'manifest.json').read_bytes()).hexdigest(),
        seeds=[2026,2027,2028],calls=list(range(7)),
        intervention='AA=A pose/A differences, BA=B pose/A differences, AB=A pose/B differences, BB=B pose/B differences. '
        'All four use the same central latent, trajectory and complete diffusion RNG stream. '
        'Pre-projection difference input alone is replaced using a temporary hook; production code is unmodified.',
        caveats='Pose-history contains temporal information; differences are not pure stylistic dynamics. '
        'Crossed pose/difference inputs can be inconsistent and out of distribution. '
        'Conditional contrasts are not attention weights or causal shares of real-world behavior. '
        'No replayed output is fed back. This does not evaluate a replacement live policy.')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with torch.inference_mode():
        for case in ('FW','SW','TR1'):
            groups=[('switch',.6,.55,.65)] if case=='FW' else [('switch',.65,.6,.7)]
            groups.append(('strong_B',.8,.55,.85))
            for group,center,lo,hi in groups:
                manifest.setdefault('groups',[]).append(dict(case=case,group=group,center=center,A=lo,B=hi))
                for seed in manifest['seeds']:
                    paths={w:captured/case/f'seed{seed}_B{w:.2f}_correction1.npz' for w in (center,lo,hi)}
                    for path in paths.values():source_hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
                    for call in manifest['calls']:
                        record=load_record(paths[center],call)
                        histories={name:load_record(paths[w],call)['history'] for name,w in [('A',lo),('B',hi)]}
                        for h in histories.values():
                            assert h[0,-1,:2].abs().max()<1e-5
                            assert abs(float(heading(model.layout.split(h[0,-1])[1])))<1e-5
                        base=dict(case=case,group=group,center=center,seed=seed,call=call,seconds=call*17/30)
                        actual=replay(model,diffusion,record,record['history'],record['latent'])
                        if not torch.equal(actual,record['prediction']):raise ValueError('Original replay changed')
                        predictions={}; metrics={}
                        for tag in ('AA','BA','AB','BB'):
                            pose,delta=histories[tag[0]],histories[tag[1]]
                            with independent_differences(model,pose,delta) as counts:
                                pred=replay(model,diffusion,record,pose,record['latent'])
                            if counts != dict(pose=diffusion.steps,difference=diffusion.steps):
                                raise ValueError('Not every denoising step received the intervention')
                            predictions[tag]=pred[0].numpy()
                            metrics[tag]=metric(pred[0],model.layout,saved['joint_names'])
                            rows.append(dict(**base,combination=tag,**metrics[tag]))
                            if tag in ('AA','BB'):
                                original=replay(model,diffusion,record,pose,record['latent'])
                                if not torch.equal(pred,original):raise ValueError('Consistent-history hook changed output')
                        if model.past._forward_pre_hooks or model.difference._forward_pre_hooks:
                            raise ValueError('Intervention hook leaked')
                        checks.append(dict(**base,actual_error=0.,AA_error=0.,BB_error=0.,steps_per_branch=diffusion.steps))
                        for key in metrics['AA']:
                            e=effects({tag:metrics[tag][key] for tag in metrics})
                            if abs(e['pose_average']+e['difference_average']-e['total'])>1e-5:
                                raise ValueError('Invalid factorial decomposition')
                            contrasts.append(dict(**base,metric=key,**e))
                        np.savez_compressed(output/f'{case}_{group}_seed{seed}_call{call:02d}.npz',
                            **predictions,history_A=histories['A'].numpy(),history_B=histories['B'].numpy(),
                            trajectory=record['trajectory'].numpy(),latent=record['latent'].numpy(),
                            rng_before=record['rng_before'].numpy(),rng_after=record['rng_after'].numpy())
                        if seed==2026 and call==6:
                            images[(case,group)]=[[model.layout.split(torch.from_numpy(predictions[tag]))[3].numpy()
                                                  for tag in pair] for pair in [('AA','AB'),('BA','BB')]]
                    print(case,group,seed,'component replay verified',flush=True)
                save_csv(output/'metrics.csv',rows);save_csv(output/'effects.csv',contrasts);save_csv(output/'checks.csv',checks)
    for (case,group),grid in images.items():
        render_comparison(grid,[['A pose + A differences','A pose + B differences'],
                                ['B pose + A differences','B pose + B differences']],saved['parents'],
                          output/f'{case}_{group}.gif',30,f'{case} {group}: same latent/noise/trajectory | one 20-frame prediction, repeated')
    manifest.update(status='complete',source_archives_sha256=source_hashes,predictions=len(rows),
                    exact_controls=3*len(checks),interventions=len(checks))
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    summarize(output,manifest,contrasts,rows)


def summarize(output,manifest,contrasts,rows):
    result=[]
    for g in manifest['groups']:
        selected=[r for r in contrasts if r['case']==g['case'] and r['group']==g['group'] and r['call']==6]
        summary=dict(**g,metrics={})
        for key in sorted({r['metric'] for r in selected}):
            group=[r for r in selected if r['metric']==key]
            summary['metrics'][key]={k:dict(mean=float(np.mean([r[k] for r in group])),
                minimum=float(min(r[k] for r in group)),maximum=float(max(r[k] for r in group)))
                for k in effects(dict(AA=0.,BA=0.,AB=0.,BB=0.))}
        summary['wrist_cells_m']={tag:float(np.mean([r['wrist_separation_m'] for r in rows
            if r['case']==g['case'] and r['group']==g['group'] and r['call']==6 and r['combination']==tag])) for tag in ('AA','BA','AB','BB')}
        result.append(summary)
    (output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    fig=Figure(figsize=(13,7));FigureCanvasAgg(fig)
    for idx,g in enumerate(manifest['groups']):
        ax=fig.add_subplot(2,3,1+('FW','SW','TR1').index(g['case'])+(3 if g['group']=='strong_B' else 0))
        for key,label in [('pose_average','Pose contribution'),('difference_average','Difference contribution'),('total','Total history contrast')]:
            means=[]
            for call in manifest['calls']:
                vals=[r[key]*100 for r in contrasts if r['case']==g['case'] and r['group']==g['group'] and r['call']==call and r['metric']=='wrist_separation_m']
                means.append(np.mean(vals))
            ax.plot(np.array(manifest['calls'])*17/30,means,label=label,marker='.')
        ax.set(title=f"{g['case']}, {g['center']:.0%} Dinosaur",xlabel='Captured call time (s)',ylabel='Signed wrist change (cm)');ax.grid(alpha=.2)
        if idx==0:ax.legend(fontsize=7)
    fig.suptitle('A-like → B-like history: factorial contributions, mean across three seeds')
    fig.tight_layout();fig.savefig(output/'component_effects.png');fig.clear()
    page='''<!doctype html><meta charset="utf-8"><title>Pose versus motion-difference history</title>
<style>body{font:17px system-ui;max-width:1200px;margin:30px auto;background:#f5f6f8;padding:0 18px}section{background:white;padding:20px;margin:20px 0;border-radius:12px}img{max-width:100%}td,th{padding:8px;text-align:right}summary{cursor:pointer}</style>
<h1>What part of history causes blend saturation?</h1><p>Final joint epoch100. Same latent, trajectory and diffusion noise; independently swap pose-history and motion-difference inputs. A/B here identify donor histories, not new latent weights.</p>
<p>Pose-history contains multiple frames and therefore also carries motion information. Crossed inputs may be out of distribution. This is a conditioning diagnostic, not a replacement live policy.</p>
<p><a href="summary.json">Numerical summary</a> · <a href="effects.csv">All factorial contrasts</a> · <a href="manifest.json">Provenance</a></p>
<section><h2>Effect over rollout calls</h2><img src="component_effects.png"><p>The two contributions average the effect of swapping each input with the other input held at A or B. They sum to the total signed contrast; they are not attention weights. Negative wrist change means narrower arms.</p></section>'''
    for s in result:
        page+=f"<section><h2>{s['case']}, latent {s['center']:.0%} Dinosaur</h2><p>History A comes from {s['A']:.0%}, history B from {s['B']:.0%} rollouts. Measurements at 3.4s, averaged over three seeds.</p><table><tr><th>Pose / differences</th><th>A differences</th><th>B differences</th></tr>"
        cells=s['wrist_cells_m']
        page+=f"<tr><th>A pose</th><td>{cells['AA']:.3f} m</td><td>{cells['AB']:.3f} m</td></tr><tr><th>B pose</th><td>{cells['BA']:.3f} m</td><td>{cells['BB']:.3f} m</td></tr></table>"
        page+=f"<details><summary>Show four predicted chunks (seed2026)</summary><p>One 20-frame prediction repeated, not continuous autoregression. Rows change pose history; columns change differences.</p><img src=\"{s['case']}_{s['group']}.gif\"></details></section>"
    (output/'index.html').write_text(page)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','captured','output'):p.add_argument('--'+key,required=True,type=Path)
    a=p.parse_args();run(a.checkpoint,a.captured,a.output)
