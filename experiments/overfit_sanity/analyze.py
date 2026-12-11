"""Validate and summarize the completed paired memorization experiment."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from walk_like_that.evaluation.overfit_sanity import gates, summarize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--review',type=Path,required=True)
    args=p.parse_args();spec=json.loads(Path('experiments/overfit_sanity/protocol.json').read_text())
    summary={'arms':{},'report_sha256':{},'limitations':[
        'Two memorized seen-style segments, not held-out generalization.',
        'Dropout/history masking disabled and Adam reset in both arms.',
        'Sampled blocks cover only the first context of each segment.',
        'Exact-target rollout error includes phase differences; compare body and world metrics separately.',
    ]}
    reports={};initial=None;identities=None;provenance=None
    for arm in ('full','reconstruction'):
        root=args.review/'results'/arm
        result=json.loads((root/'result.json').read_text())
        history=json.loads((root/'training_history.json').read_text())
        assert result['status']=='complete' and result['updates']==2000
        assert len(history)==2000 and [r['update'] for r in history]==list(range(1,2001))
        assert all(np.isfinite(v) for r in history for v in r.values())
        assert all(r['objective']==r['loss' if arm=='full' else 'reconstruction'] for r in history)
        pr=result['provenance']
        for k,expected in [('checkpoint_sha256',spec['checkpoint_sha256']),('dataset_sha256',spec['remote_data_sha256']),('selected_data_sha256',spec['selected_data_sha256'])]:assert pr[k]==expected
        common={k:pr[k] for k in ('checkpoint_sha256','dataset_sha256','selected_data_sha256','protocol_sha256','schedule_sha256','source_epoch','source_step','windows')}
        if provenance is None:provenance=common
        else:assert common==provenance
        reports[arm]={};epochs={}
        for update in spec['checkpoints']:
            directory=root/f'update_{update:05d}';path=directory/'report.json'
            r=json.loads(path.read_text());reports[arm][update]=r
            assert r['protocol']==spec and r['updates']==update
            assert r['denoising_predictions']==2320 and r['sampled_blocks']==12 and r['rollouts']==24
            assert len(r['records'])==2356 and len(r['windows'])==58
            ids=set()
            for row in r['records']:
                assert all(np.isfinite(v) for v in row['metrics'].values())
                if row['stage']=='denoise':key=(row['stage'],row['id'],row['noise_bank'],row['seed'],row['t'])
                else:key=(row['stage'],row['segment'],row['setting'],row['seed'])
                ids.add(key)
            assert len(ids)==2356
            if identities is None:identities=ids
            else:assert ids==identities
            recomputed=summarize(r['records'])
            assert recomputed.keys()==r['metrics'].keys()
            for k,v in recomputed.items():assert np.isclose(v,r['metrics'][k],rtol=1e-12,atol=1e-12)
            if update==0:
                if initial is None:initial=r['metrics']
                else:
                    assert max(abs(v-initial[k]) for k,v in r['metrics'].items())<1e-7
            for filename,count in [('blocks.gif',10),('rollouts.gif',150)]:
                with Image.open(directory/filename) as gif:
                    assert gif.n_frames==count
                    if update in (0,2000):
                        for frame in ([9] if filename=='blocks.gif' else [15,75,135]):
                            gif.seek(frame);gif.convert('RGB').save(args.review/f'{arm}_{update}_{filename[:-4]}_{frame}.png')
            arrays=list(directory.glob('*.npz'));assert len(arrays)==36
            for file in arrays:
                with np.load(file) as raw:
                    assert all(np.isfinite(raw[k]).all() for k in raw.files)
                    assert raw['features'].shape==raw['target'].shape
                    assert len(raw['features'])==(20 if file.stem.endswith('_block') else 300)
            summary['report_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
            metric=r['metrics']
            epochs[str(update)]={'metrics':metric,'fresh_mse':{style:float(np.mean([metric[f'denoise/fresh_noise/t{t}/{style}/feature_mse'] for t in range(8)])) for style in ('Neutral','Zombie')}}
        calculated=gates(reports[arm][0],reports[arm][2000],spec)
        assert calculated==result['gates'] and result['denoising_gate_pass']==all(v['pass'] for v in calculated.values())
        summary['arms'][arm]={'result':result,'checkpoints':epochs,
                              'training_50_update_means':[{k:float(np.mean([r[k] for r in history[start:start+50]])) for k in history[0]} for start in range(0,2000,50)]}
    (args.review/'comparison.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    settings=('bias_0_0_correction_0','bias_0_0_correction_1','bias_2_-1_correction_0','bias_2_-1_correction_1')
    for row,style in enumerate(('Neutral','Zombie')):
        for arm,color in [('full','#4477aa'),('reconstruction','#ee7733')]:
            points=summary['arms'][arm]['checkpoints']
            axes[row,0].plot(spec['checkpoints'],[points[str(u)]['fresh_mse'][style] for u in spec['checkpoints']],'-o',label=arm,color=color)
            offset=-.18 if arm=='full' else .18
            for col,metric in [(1,'joint_error_m'),(2,'body_joint_error_m')]:
                vals=[100*points['2000']['metrics'][f'rollout/{s}/{style}/{metric}'] for s in settings]
                axes[row,col].bar(np.arange(4)+offset,vals,.36,label=arm,color=color)
                axes[row,col].set_xticks(np.arange(4),['0,0 / off','0,0 / on','2,-1 / off','2,-1 / on'],rotation=20)
                axes[row,col].set_ylabel('Mean joint error (cm)');axes[row,col].set_xlabel('Attention biases / trajectory correction')
        axes[row,0].set_yscale('log');axes[row,0].set_xlabel('Optimizer updates');axes[row,0].set_ylabel('Fresh-noise MSE')
        axes[row,0].set_title(style+': denoising');axes[row,0].legend()
        axes[row,1].set_title(style+': world rollout error')
        axes[row,2].set_title(style+': body-relative rollout error')
    fig.suptitle('Denoising success versus free-running rollout | two memorized segments, fixed endpoint 2,000')
    fig.tight_layout();fig.savefig(args.review/'comparison.png',dpi=150);plt.close(fig)
    print('Validated eight complete reports, 16 GIFs and 288 raw evaluations. Both denoising gates pass.')
    for arm in summary['arms']:
        print('\n',arm)
        for update in (0,500,1000,2000):
            m=summary['arms'][arm]['checkpoints'][str(update)]['metrics']
            for style in ('Neutral','Zombie'):
                print(update,style,'freshMSE',summary['arms'][arm]['checkpoints'][str(update)]['fresh_mse'][style],
                      't7 joint cm',100*m[f'denoise/fresh_noise/t7/{style}/joint_error_m'],
                      'block cm',[round(100*m[f'sampled_block/{s}/{style}/joint_error_m'],3) for s in ('bias_0_0','bias_2_-1')])
        m=summary['arms'][arm]['checkpoints']['2000']['metrics']
        for style in ('Neutral','Zombie'):
            for s in settings:
                print(style,s,{k:round(m[f'rollout/{s}/{style}/{k}']*100,3) for k in ('joint_error_m','body_joint_error_m','arm_joint_error_m','root_xy_error_m','joint_error_at_1s_m','joint_error_at_3s_m','joint_error_at_10s_m')})


if __name__=='__main__':main()
