"""Compare available complete pairs; explicitly retain missing arms as pending.

python experiments/velocity_replication/analyze.py \
  --review runs/carc/velocity_replication/review \
  --original runs/carc/loss_ablation/review/results
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from walk_like_that.evaluation.benchmark import macro_mean
from walk_like_that.evaluation.select_checkpoint import paired_interval


ARMS = ('control', 'velocity_003')
PRIMARY = 'validation/heldout/weighted_mse'
PREFIX = 'rollout_eval/heldout/common/'


def group(rows, field, keys):
    return {str(value): {k: macro_mean([r for r in rows if r[field] == value], k) for k in keys}
            for value in sorted({r[field] for r in rows})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    args = parser.parse_args()
    roots = {'original': args.original,
             '2027': args.review/'results/training/seed_2027',
             '2028': args.review/'results/training/seed_2028'}
    reports, hashes = {}, {}
    expected_manifest = None
    summary = {'complete_pairs': {}, 'incomplete_pairs': {}, 'epoch_metrics': {},
               'available_endpoints': {}, 'report_sha256': hashes}
    for label, root in roots.items():
        reports[label] = {}
        summary['epoch_metrics'][label] = {}
        summary['available_endpoints'][label] = {}
        for arm in ARMS:
            path = root/arm/'evaluation/epoch_0029/report.json'
            if not path.exists():
                continue
            summary['epoch_metrics'][label][arm] = {}
            for epoch in (27, 28, 29):
                directory = root/arm/'evaluation'/f'epoch_{epoch:04d}'
                p = directory/'report.json'
                r = json.loads(p.read_text())
                assert r['denoising_predictions'] == 24576
                assert r['rollout_count'] == len(r['rollouts']) == 96
                assert len(r['clip_scores']) == 48
                assert all(np.isfinite(v) for v in r['metrics'].values())
                assert (r['style_weight'], r['past_weight']) == (2., -1.)
                expected_manifest = expected_manifest or r['manifest']
                assert r['manifest'] == expected_manifest
                identities = {(x['reference_index'], x['seed'], x['command'], x['history']) for x in r['rollouts']}
                assert len(identities) == 96
                for row in r['rollouts']:
                    assert all(np.isfinite(row[k]) for k in row['kinematic_metrics'])
                raw = json.loads((directory/'denoising.json').read_text())
                assert len(raw) == 24576 and all(np.isfinite(x['mse']) for x in raw)
                with Image.open(directory/'rollouts.gif') as gif:
                    assert gif.n_frames == 150
                hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
                summary['epoch_metrics'][label][arm][str(epoch)] = r['metrics']
            reports[label][arm] = r
            common = [x for x in r['rollouts'] if x['history'] == 'common']
            heldout = [x for x in common if x['split'] == 'heldout']
            denoise_seeds = {str(seed): sum(w*macro_mean(
                [x for x in raw if x['split']=='heldout' and x['seed']==seed
                 and x['history']==history and x['condition']=='matched'], 'mse')
                for history,w in r['manifest']['primary_history_weights'].items())
                for seed in r['manifest']['seeds']}
            summary['available_endpoints'][label][arm] = {
                'metrics': r['metrics'], 'per_style': group(common, 'style', common[0]['kinematic_metrics']),
                'heldout_by_seed': group(heldout, 'seed', heldout[0]['kinematic_metrics']),
                'heldout_by_command': group(heldout, 'command', heldout[0]['kinematic_metrics']),
                'heldout_denoising_by_seed': denoise_seeds,
                'heldout_style_mse': {s: float(np.mean([x['mse'] for x in r['clip_scores'] if x['style']==s]))
                                      for s in r['manifest']['holdout_styles']},
            }
        if len(reports[label]) != 2:
            summary['incomplete_pairs'][label] = {'available': list(reports[label]),
                'missing': [a for a in ARMS if a not in reports[label]], 'comparison': None}
            continue
        a, b = [reports[label][arm] for arm in ARMS]
        delta = {k:100*(b['metrics'][k]/v-1) for k,v in a['metrics'].items() if v != 0}
        gates = {'pose_improves_10pct': delta[PREFIX+'pose_mean_error_m'] <= -10,
                 'denoising_within_5pct': delta[PRIMARY] <= 5}
        for metric in ('position_drift_m','yaw_error_rad','bone_length_error_m','ankle_sliding_proxy_mps'):
            gates[metric+'_within_10pct'] = delta[PREFIX+metric] <= 10
        for style in a['manifest']['holdout_styles']:
            x,y = [summary['available_endpoints'][label][arm]['per_style'][style]['pose_mean_error_m'] for arm in ARMS]
            gates[style+'_pose_within_5pct'] = y <= 1.05*x
        summary['complete_pairs'][label] = {'change_percent':delta, 'gates':gates,
            'eligible':all(gates.values()), 'paired_denoising_delta_ci95':paired_interval(a,b)}
    summary['diagnostic_reports_available'] = [a for a in ARMS if (args.review/'results/diagnostics'/a/'report.json').exists()]
    summary['status'] = ('Partial training comparison' if summary['incomplete_pairs'] else 'All three training pairs complete') + '; reference diagnostics analyzed separately.'
    summary['limitations'] = 'Same pretrained initialization, two development styles; clip bootstrap is not training-seed uncertainty.'
    (args.review/'comparison.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')

    plot = ((PRIMARY,'Denoising MSE',5), (PREFIX+'pose_mean_error_m','Pose error',-10),
            (PREFIX+'wrist_separation_error_m','Wrist span error',None),
            (PREFIX+'position_drift_m','Position error',10), (PREFIX+'yaw_error_rad','Heading error',10),
            (PREFIX+'ankle_sliding_proxy_mps','Sliding proxy',10))
    fig, axes = plt.subplots(2,3,figsize=(11,6))
    labels = list(summary['complete_pairs'])
    for ax,(key,title,gate) in zip(axes.flat,plot):
        values = [summary['complete_pairs'][s]['change_percent'][key] for s in labels]
        ax.bar(labels,values,color=['#4477aa','#ee7733','#228833'][:len(labels)])
        ax.axhline(0,color='black',linewidth=.7)
        if gate is not None: ax.axhline(gate,color='red',linestyle='--',linewidth=1)
        for i,v in enumerate(values): ax.annotate(f'{v:+.1f}%',(i,v),ha='center',va='bottom' if v>=0 else 'top',fontsize=9)
        ax.set(title=title,ylabel='Change vs paired control (%)')
        ax.margins(y=.3)
    fig.suptitle('Paired epoch-29 review | lower is better | dashed line = gate\n' +
                 ('Incomplete pairs: '+', '.join(summary['incomplete_pairs']) if summary['incomplete_pairs'] else 'Original continuation and two independent continuation RNG streams'))
    fig.tight_layout(); fig.savefig(args.review/'paired_comparison.png',dpi=150); plt.close(fig)
    for arm in ARMS:
        path=roots['2027']/arm/'evaluation/epoch_0029/rollouts.gif'
        if not path.exists():continue
        with Image.open(path) as gif:
            sheet=Image.new('RGB',(gif.width,3*(gif.height+28)),'white')
            draw=ImageDraw.Draw(sheet)
            for row,seconds in enumerate((1,5,9)):
                gif.seek(seconds*15)
                draw.text((10,row*(gif.height+28)+7),f'Seed 2027, {arm}, simulated time ~{seconds}s',fill='black')
                sheet.paste(gif.convert('RGB'),(0,row*(gif.height+28)+28))
            sheet.save(args.review/f'seed2027_{arm}_frames.png')
    for label,r in summary['complete_pairs'].items():
        print(label,'MSE delta CI',r['paired_denoising_delta_ci95'],'failed gates',[k for k,v in r['gates'].items() if not v])
    print('Incomplete:',summary['incomplete_pairs'],'diagnostic reports:',summary['diagnostic_reports_available'])


if __name__ == '__main__':
    main()
