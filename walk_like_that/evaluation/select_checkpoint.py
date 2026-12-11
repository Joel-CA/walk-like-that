"""Predeclared, paired checkpoint selection for the learning-rate experiment."""
import argparse
import json
from pathlib import Path

import numpy as np


CANDIDATES = ('continuation', 'history_mask_50', 'velocity_contact')
PRIMARY = 'validation/heldout/weighted_mse'
GUARDRAILS = ('rollout_eval/heldout/common/position_drift_m',
              'rollout_eval/heldout/common/pose_mean_error_m')


def paired_interval(baseline, candidate, seed=719, samples=2000):
    """Stratified paired bootstrap at clip level; windows are not independent."""
    def index(report):
        return {(r['style'],r['filename']):r['mse'] for r in report['clip_scores'] if r['split']=='heldout'}
    a,b = index(baseline),index(candidate)
    if set(a)!=set(b) or not a:
        raise ValueError('Paired evaluation clip identities differ')
    rng=np.random.default_rng(seed)
    means=[]
    for style in sorted({s for s,_ in a}):
        keys=sorted(k for k in a if k[0]==style)
        delta=np.array([b[k]-a[k] for k in keys])
        means.append(rng.choice(delta,size=(samples,len(delta)),replace=True).mean(1))
    draws=np.mean(means,axis=0)
    return np.quantile(draws,[.025,.975]).tolist()


def choose(reports):
    baseline=reports['continuation']
    manifest=baseline['manifest']
    expected_predictions=len(manifest['windows'])*len(manifest['seeds'])*manifest['diffusion_steps']*4
    expected_rollouts=len(manifest['rollouts'])*len(manifest['seeds'])*len(manifest['commands'])*2
    comparisons={}
    for name in CANDIDATES:
        report=reports[name]
        if report['manifest']!=manifest or report['denoising_predictions']!=expected_predictions or report['rollout_count']!=expected_rollouts:
            raise ValueError(f'Incomplete or incompatible evaluation: {name}')
        if not all(np.isfinite(v) for v in report['metrics'].values()):
            raise ValueError(f'Nonfinite metrics: {name}')
        ci=paired_interval(baseline,report)
        guardrails={k:report['metrics'][k] <= 1.1*baseline['metrics'][k] for k in GUARDRAILS}
        comparisons[name]=dict(score=report['metrics'][PRIMARY], paired_delta_ci95=ci,
                               guardrails=guardrails, eligible=ci[1]<0 and all(guardrails.values()))
    eligible=[n for n in CANDIDATES if comparisons[n]['eligible']]
    selected=min(eligible,key=lambda n:comparisons[n]['score']) if eligible else 'continuation'
    return dict(selected=selected, comparisons=comparisons,
                reason='Lowest eligible held-out score' if eligible else 'Retain continuation: no alternative passes both paired interval and rollout guardrails',
                caveat='Exploratory selection on two validation styles; proxies are not style accuracy.')


def main():
    import torch
    import yaml
    from .benchmark import digest
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reports',required=True)
    p.add_argument('--checkpoints',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--config',required=True)
    p.add_argument('--learning-rate',required=True,type=float)
    args=p.parse_args()
    reports={name:json.loads((Path(args.reports)/name/'report.json').read_text()) for name in CANDIDATES}
    decision=choose(reports)
    for name,report in reports.items():
        path=Path(args.checkpoints)/f'{name}.pt'
        if digest(path)!=report['checkpoint']['checkpoint_sha256']:
            raise ValueError(f'Evaluation/checkpoint checksum differs: {name}')
    source=Path(args.checkpoints)/f'{decision["selected"]}.pt'
    saved=torch.load(source,map_location='cpu',weights_only=False)
    if saved['epoch']+1!=24:
        raise ValueError('Refinement requires an epoch-24 checkpoint')
    config={**saved['config'],'learning_rate':args.learning_rate,'epochs':30}
    decision.update(checkpoint=str(source.resolve()),checkpoint_sha256=digest(source),
                    source_epoch=24,target_epoch=30,learning_rate=args.learning_rate,
                    report_sha256={n:digest(Path(args.reports)/n/'report.json') for n in CANDIDATES})
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    Path(args.config).write_text(yaml.safe_dump(config,sort_keys=False))
    Path(args.output).write_text(json.dumps(decision,indent=2))
    print(json.dumps(decision,indent=2))


if __name__=='__main__':
    main()
