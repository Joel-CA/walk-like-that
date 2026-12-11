"""Run an explicit shard of the frozen single-style or transition evaluation."""
import argparse
import itertools
import json
from pathlib import Path
import pickle

import numpy as np
import torch

from .benchmark import digest
from .classifier_validation import validate_acceptance
from .reproduction_schedule import cases, commands, make_schedule, transition_result
from .source_roundtrip import canonical_name
from .style_accuracy import StyleClassifier, generated_windows
from ..data.reproduction_protocol import json_hash, validate_manifest
from ..demo import motion_features, save_rollout
from ..inference.rollout import rollout
from ..train_diffusion import load_checkpoint


@torch.no_grad()
def run(checkpoint, data, data_manifest, schedule, classifier, classifier_acceptance,
        output, kind, start, count, device='cpu'):
    if start < 0 or count < 1:raise ValueError('Explicit nonnegative start and positive count required')
    protocol=json.loads(Path(data_manifest).read_text())
    schedule=json.loads(Path(schedule).read_text())
    acceptance=json.loads(Path(classifier_acceptance).read_text())
    with open(data,'rb') as f:dataset=pickle.load(f)
    model,diffusion,saved=load_checkpoint(checkpoint,device)
    validate_manifest(dataset,model.config,protocol)
    if (saved.get('data_protocol_sha256') != json_hash(protocol) or saved.get('diagnostic_only') or
        saved['epoch']+1 != model.config.epochs):
        raise ValueError('Final fixed-epoch protocol checkpoint required')
    if schedule != make_schedule(protocol,acceptance):raise ValueError('Frozen evaluation schedule mismatch')
    classifier_saved=torch.load(classifier,map_location='cpu',weights_only=False)
    validate_acceptance(classifier_saved,classifier,data,dataset,acceptance)
    scoring=StyleClassifier(classifier_saved['feature_dim'],len(classifier_saved['styles'])).to(device).eval()
    scoring.load_state_dict(classifier_saved['model'])
    selected=list(itertools.islice(cases(schedule,kind),start,start+count))
    if len(selected)!=count:raise ValueError('Evaluation shard exceeds scheduled cases')
    lookup={canonical_name(m['filename']):m for m in dataset['motions']}
    def features(ref,length=None,anchor=0):
        return motion_features(lookup[ref['filename']],saved['parents'],ref['start'],
                               length or ref['length'],anchor=anchor).to(device)
    common=schedule['references'][schedule['common_history']['style']][0]
    history=features(common,model.config.past_frames,model.config.past_frames-1)
    output=Path(output)/kind;output.mkdir(parents=True,exist_ok=True)
    checkpoint_sha=digest(checkpoint);schedule_sha=json_hash(schedule)
    for case in selected:
        path=output/(case['id']+'.npz');report_path=path.with_suffix('.json')
        if path.exists() or report_path.exists():raise ValueError(f'Refusing to overwrite evaluation case {case["id"]}')
        target=features(case['reference']);kwargs={}
        if kind=='transition':
            before=model.encode_style(features(case['source_reference'])[None]);after=model.encode_style(target[None])
            kwargs=dict(latent_schedule=lambda frame:before if frame<case['switch_frame'] else after,
                        style_change_frames=(case['switch_frame'],))
        torch.manual_seed(case['seed'])
        result=rollout(model,diffusion,history,target,torch.from_numpy(commands(schedule,case)).to(device),
                       **schedule['inference'],**kwargs)
        if not all(torch.isfinite(v).all() for v in result.values()):raise FloatingPointError('Nonfinite evaluation rollout')
        report=dict(case=case,schedule_sha256=schedule_sha,checkpoint_sha256=checkpoint_sha,
                    data_protocol_sha256=json_hash(protocol),classifier_sha256=acceptance['checkpoint_sha256'])
        if kind=='transition':
            switch=case['switch_frame']
            windows=generated_windows(result['features'][switch:].cpu().numpy(),model.layout,8).to(device)
            labels=scoring(windows)[0].argmax(-1).cpu().numpy()
            report['transition']=transition_result(labels,classifier_saved['styles'].index(case['style']),switch,schedule['fps'])
            report['predicted_post_switch_labels']=labels.tolist()
            result['style_labels']=torch.tensor([dataset['styles'].index(case['source_style'])]*switch+
                [dataset['styles'].index(case['style'])]*(len(result['features'])-switch),device=device)
        save_rollout(path,result,saved,case['style'],lookup[common['filename']]['offsets'])
        report['rollout_sha256']=digest(path)
        report_path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(case['id'],flush=True)
    return dict(kind=kind,start=start,count=count,total_required=schedule[kind]['count'])


def summarize_transitions(directory, schedule_path):
    """Verify case identity/provenance and report missing-pair coverage explicitly."""
    schedule=json.loads(Path(schedule_path).read_text());expected={c['id']:c for c in cases(schedule,'transition')}
    seen={};checkpoints=set()
    for path in sorted(Path(directory).glob('transition_*.json')):
        report=json.loads(path.read_text());case=report['case'];key=case['id']
        if key not in expected or key in seen or case != expected[key]:raise ValueError('Invalid or duplicate transition case')
        if report['schedule_sha256']!=json_hash(schedule) or report['classifier_sha256']!=schedule['classifier_sha256']:
            raise ValueError('Mixed transition protocol/classifier')
        if digest(path.with_suffix('.npz'))!=report['rollout_sha256']:raise ValueError('Transition rollout checksum mismatch')
        measured=transition_result(report['predicted_post_switch_labels'],schedule['styles'].index(case['style']),
                                    case['switch_frame'],schedule['fps'])
        if measured!=report['transition']:raise ValueError('Transition score mismatch')
        seen[key]=report;checkpoints.add(report['checkpoint_sha256'])
    if len(checkpoints)>1:raise ValueError('Mixed transition checkpoints')
    pairs={}
    for report in seen.values():
        c=report['case'];key=c['source_style']+'->'+c['style'];pairs.setdefault(key,[]).append(report['transition']['success'])
    complete=len(seen)==len(expected)
    return dict(complete=complete,cases_observed=len(seen),cases_required=len(expected),
                success_rate=sum(r['transition']['success'] for r in seen.values())/len(seen) if complete else None,
                per_pair={k:dict(observed=len(v),required=5,success_rate=sum(v)/5 if len(v)==5 else None) for k,v in pairs.items()},
                missing_cases=sorted(set(expected)-set(seen)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','data','data-manifest','schedule','classifier','classifier-acceptance','output'):
        p.add_argument('--'+key,required=True)
    p.add_argument('--kind',choices=('single','transition'),required=True)
    p.add_argument('--start',type=int,default=0);p.add_argument('--count',type=int,required=True)
    p.add_argument('--device',default='cpu')
    print(json.dumps(run(**vars(p.parse_args())),indent=2))


if __name__=='__main__':main()
