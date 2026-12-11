"""Four-setting transfer check on production and tiny-set diagnostic checkpoints."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from .benchmark import digest, evaluate, evaluation_state, macro_mean
from .inference_sweep import arguments, load_inputs, select_setting, setting_name
from .kinematic_metrics import pose_metrics, pose_breakdown_metrics
from .overfit_sanity import exact_metrics
from .source_roundtrip import canonical_name
from .training_preview import render_comparison
from ..data.motion_repr import heading
from ..demo import motion_features
from ..utils.experiment import ExperimentLogger


SETTINGS = [(0.,0.),(2.,0.),(0.,-1.),(2.,-1.)]


def validate_probes(data, config, spec):
    for key in ('fps','past_frames','future_frames','diffusion_steps'):
        if spec[key]!=getattr(config,key):raise ValueError(f'Probe configuration mismatch: {key}')
    motions={canonical_name(m['filename']):m for m in data['motions']}
    if len(motions)!=len(data['motions']):raise ValueError('Ambiguous canonical filenames')
    if [r['id'] for r in spec['cases']]!=list(range(len(spec['cases']))):raise ValueError('Probe IDs must be contiguous')
    exclusions=defaultdict(list)
    for s in spec['memorized_segments']:
        exclusions[s['filename']].extend([(s['start'],s['start']+config.past_frames+spec['memorized_horizon']),
                                          (s['reference_start'],s['reference_start']+s['reference_length'])])
    length=config.past_frames+config.future_frames
    for case in spec['cases']:
        m=motions[case['filename']];a=case['start']
        if m['style_name']!=case['style'] or case['style'] in data['holdout_styles']:raise ValueError('Probes require matching seen styles')
        if not 0<=a<a+length<=len(m['global_root_positions']):raise ValueError('Target out of bounds')
        if case['group']=='memorized':
            segments=[s for s in spec['memorized_segments'] if s['filename']==case['filename']]
            if not any(s['start']<=a and a+length<=s['start']+config.past_frames+spec['memorized_horizon'] for s in segments):raise ValueError('Target is not memorized')
        elif case['group'] in ('new_same_clip','new_action'):
            if any(a<end and start<a+length for start,end in exclusions[case['filename']]):raise ValueError('Additional target overlaps memorized data/reference')
            if (case['group']=='new_same_clip') != bool(exclusions[case['filename']]):raise ValueError('Incorrect additional target group')
        else:raise ValueError('Unknown probe group')
        for label in ('reference','wrong_reference'):
            ref=case[label];rm=motions[ref['filename']];b=ref['start'];size=ref['length']
            if not 0<=b<b+size<=len(rm['global_root_positions']):raise ValueError('Reference out of bounds')
            if (rm['style_name']==case['style'])!=(label=='reference'):raise ValueError('Reference style mismatch')
            if ref['filename']==case['filename'] and a<b+size and b<a+length:raise ValueError('Reference overlaps target')
    common=spec['common_history'];m=motions[common['filename']]
    if not 0<=common['start']<common['start']+config.past_frames<=len(m['global_root_positions']):raise ValueError('Common history out of bounds')
    return motions


def probe_blocks(model,diffusion,data,spec,output,style_weight,past_weight,video=True):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    c=model.config;layout=model.layout;device=next(model.parameters()).device
    motions=validate_probes(data,c,spec);parents=data['parent_indices'];names=data['joint_names']
    common=spec['common_history']
    history_common=motion_features(motions[common['filename']],parents,common['start'],c.past_frames,c.past_frames-1).to(device)
    records=[];swaps=[];pictures={}
    with evaluation_state(model):
        for case in spec['cases']:
            content=motion_features(motions[case['filename']],parents,case['start'],c.past_frames+c.future_frames,c.past_frames-1).to(device)
            target=content[c.past_frames:];yaw=heading(layout.split(target)[1])
            trajectory=torch.cat((target[:,:2],yaw.sin()[:,None],yaw.cos()[:,None]),-1)
            ref=case['reference'];reference=motion_features(motions[ref['filename']],parents,ref['start'],ref['length']).to(device)
            wrong=case['wrong_reference'];wrong_reference=motion_features(motions[wrong['filename']],parents,wrong['start'],wrong['length']).to(device)
            latents={'matched':model.encode_style(reference[None]),'wrong':model.encode_style(wrong_reference[None])}
            if case['id'] in spec['video_case_ids']:pictures[(case['id'],'target')]=layout.split(target)[3].cpu().numpy()
            for seed in spec['seeds']:
                for history_name,history in [('matched',content[:c.past_frames]),('common',history_common)]:
                    predictions={}
                    for ref_name,latent in latents.items():
                        torch.manual_seed(seed)
                        pred=diffusion.sample(model,history[None],trajectory[None],latent,style_weight,past_weight)[0]
                        if not torch.isfinite(pred).all():raise FloatingPointError('Nonfinite transfer block')
                        predictions[ref_name]=pred
                        measurements={**pose_metrics(pred,reference,layout,names,c.fps),
                                      **pose_breakdown_metrics(pred,reference,layout,names)}
                        # Counterfactual histories/references have no exact memorization target.
                        if history_name=='matched' and ref_name=='matched':
                            measurements.update({'exact_'+k:v[0] for k,v in exact_metrics(pred[None],target[None],layout,names).items()})
                        records.append({**case,'history':history_name,'reference_condition':ref_name,'seed':seed,'metrics':measurements})
                        name=f'case{case["id"]}_{history_name}_{ref_name}_seed{seed}'
                        np.savez_compressed(output/f'{name}.npz',features=pred.cpu().numpy())
                        if case['id'] in spec['video_case_ids'] and seed==spec['seeds'][0]:pictures[(case['id'],history_name+'_'+ref_name)]=layout.split(pred)[3].cpu().numpy()
                    delta=layout.split(predictions['matched'])[3]-layout.split(predictions['wrong'])[3]
                    swaps.append({**case,'history':history_name,'seed':seed,
                                  'position_change_m':float(delta.norm(dim=-1).mean()),
                                  'feature_rms':float((predictions['matched']-predictions['wrong']).square().mean().sqrt())})
    groups=defaultdict(list);metrics={}
    for row in records:groups[(row['group'],row['style'],row['history'],row['reference_condition'])].append(row)
    for group,rows in groups.items():
        for key in rows[0]['metrics']:metrics['probe/'+'/'.join(group)+'/'+key]=float(np.mean([r['metrics'][key] for r in rows]))
    for group in {r['group'] for r in swaps}:
        for style in {r['style'] for r in swaps}:
            for history in ('matched','common'):
                selected=[r for r in swaps if r['group']==group and r['style']==style and r['history']==history]
                for key in ('position_change_m','feature_rms'):metrics[f'swap/{group}/{style}/{history}/{key}']=float(np.mean([r[key] for r in selected]))
    if not all(np.isfinite(v) for v in metrics.values()):raise FloatingPointError('Nonfinite transfer probe')
    expected=len(spec['cases'])*len(spec['seeds'])*4
    if len(records)!=expected:raise ValueError('Incomplete transfer probe')
    report={'spec':spec,'style_weight':style_weight,'past_weight':past_weight,'predictions':len(records),
            'records':records,'reference_swaps':swaps,'metrics':metrics,
            'caveat':'New means outside tiny-set fine-tuning, not unseen in full-data pretraining. Exact scores only native/matched history+reference.'}
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if video:
        conditions=('target','matched_matched','matched_wrong','common_matched','common_wrong')
        selected=[spec['cases'][i] for i in spec['video_case_ids']]
        render_comparison([[pictures[(row['id'],condition)] for row in selected] for condition in conditions],
            [[f'{row["style"]} {row["group"]}: {condition}' for row in selected] for condition in conditions],
            parents,output/'blocks.gif',c.fps,'Native-command blocks | fixed noise | wrong-reference/common-history are counterfactual controls')
    return report


def seen_guardrails(report, baseline):
    checks={}
    for style in ('Neutral','Zombie'):
        for metric in ('position_drift_m','yaw_error_rad','ankle_sliding_proxy_mps'):
            def score(r):return macro_mean([x for x in r['rollouts'] if x['style']==style and x['history']=='common'],metric)
            checks[f'{style}/{metric}_within_10pct']=score(report)<=1.1*score(baseline)
    return checks


def select_transfer_setting(reports):
    decision=select_setting(reports,SETTINGS)
    baseline=reports[setting_name(2.,-1.)]
    for setting,entry in decision['comparisons'].items():
        entry['seen_guardrails']=seen_guardrails(reports[setting],baseline)
        entry['transfer_eligible']=entry['eligible'] and all(entry['seen_guardrails'].values())
    eligible=[s for s,e in decision['comparisons'].items() if e['transfer_eligible']]
    decision['selected']=min(eligible,key=lambda s:decision['comparisons'][s]['pose_mean_error_m']) if eligible else setting_name(2.,-1.)
    decision['qualified']=bool(eligible)
    return decision


def main():
    args,options=arguments(__doc__)
    # Existing input parser handles the unchanged full validation manifest.
    model,diffusion,data,manifest,provenance=load_inputs(args)
    spec=json.loads(Path('experiments/inference_transfer/probes.json').read_text())
    inputs=json.loads(Path('experiments/inference_transfer/inputs.json').read_text())
    matches=[name for name,v in inputs.items() if v['sha256']==provenance['checkpoint_sha256']]
    if len(matches)!=1:raise ValueError('Unrecognized transfer checkpoint')
    name=matches[0];production=inputs[name]['production']
    provenance.update(checkpoint_label=name,production_checkpoint=production,
                      diagnostic_updates=inputs[name].get('diagnostic_updates',0),
                      probe_sha256=digest('experiments/inference_transfer/probes.json'))
    output=Path(args['output'])
    if (output/'started.json').exists():raise ValueError('Refusing to overwrite transfer run')
    output.mkdir(parents=True,exist_ok=True)
    (output/'started.json').write_text(json.dumps(provenance,indent=2)+'\n')
    reports={}
    with ExperimentLogger(options,output,'inference-transfer',{**provenance,'settings':SETTINGS}) as logger:
        for i,(sw,pw) in enumerate(SETTINGS):
            setting=setting_name(sw,pw);folder=output/setting
            probe=probe_blocks(model,diffusion,data,spec,folder/'probes',sw,pw)
            probe.update(provenance=provenance,wandb=logger.metadata)
            (folder/'probes/report.json').write_text(json.dumps(probe,indent=2,allow_nan=False)+'\n')
            logger.log({**probe['metrics'],'bias/style':sw,'bias/past':pw},i)
            logger.video('preview/'+setting+'/blocks',folder/'probes/blocks.gif',i)
            if production:
                report=evaluate(model,diffusion,data,manifest,folder/'benchmark',video=True,rollout_only=True,style_weight=sw,past_weight=pw)
                report.update(provenance=provenance,wandb=logger.metadata)
                (folder/'benchmark/report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
                reports[setting]=report;logger.log(report['metrics'],i)
                logger.video('preview/'+setting+'/rollouts',folder/'benchmark/rollouts.gif',i)
            print(f'Completed {name}: setting {i+1}/4, {probe["predictions"]} blocks',flush=True)
        decision=select_transfer_setting(reports) if production else None
        result={'status':'complete','settings_completed':4,'probe_predictions':4*probe['predictions'],
                'benchmark_rollouts':sum(r['rollout_count'] for r in reports.values()),'decision':decision,
                'provenance':provenance,'wandb':logger.metadata,
                'next_step':'Require a common qualifying setting on both production checkpoints and visual review; otherwise retain (+2,-1). Diagnostic checkpoints do not select production settings.'}
        (output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        logger.log({'progress/settings':4,'progress/probe_predictions':result['probe_predictions']},4)


if __name__=='__main__':main()
