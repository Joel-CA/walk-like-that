"""Verify the downloaded transfer batch and recompute its predeclared decisions."""
import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from walk_like_that.evaluation.benchmark import digest, summarize
from walk_like_that.evaluation.inference_sweep import setting_name
from walk_like_that.evaluation.inference_transfer import SETTINGS, select_transfer_setting


def analyze(root):
    root=Path(root)
    for name,sha in json.loads((root/'review_manifest.json').read_text()).items():
        assert digest(root/name)==sha,name
    inputs=json.loads(Path('experiments/inference_transfer/inputs.json').read_text())
    results={};counts=defaultdict(int);comparison={}
    for name,info in inputs.items():
        folder=root/'results'/name
        result=json.loads((folder/'result.json').read_text())
        assert result['status']=='complete' and result['settings_completed']==4
        assert result['provenance']['checkpoint_sha256']==info['sha256']
        assert result['probe_predictions']==768 and result['benchmark_rollouts']==(384 if info['production'] else 0)
        benchmarks={};blocks={}
        for sw,pw in SETTINGS:
            setting=setting_name(sw,pw);path=folder/setting
            probe=json.loads((path/'probes/report.json').read_text());spec=probe['spec']
            assert probe['style_weight']==sw and probe['past_weight']==pw
            assert len(probe['records'])==probe['predictions']==192
            expected=set(itertools.product(range(len(spec['cases'])),spec['seeds'],('matched','common'),('matched','wrong')))
            actual={(r['id'],r['seed'],r['history'],r['reference_condition']) for r in probe['records']}
            assert actual==expected
            grouped=defaultdict(list);arrays={}
            for r in probe['records']:
                assert all(r[k]==v for k,v in spec['cases'][r['id']].items())
                assert all(np.isfinite(v) for v in r['metrics'].values())
                assert ('exact_joint_error_m' in r['metrics'])==(r['history']=='matched' and r['reference_condition']=='matched')
                key=f'case{r["id"]}_{r["history"]}_{r["reference_condition"]}_seed{r["seed"]}'
                with np.load(path/'probes'/f'{key}.npz') as f:a=f['features']
                assert a.shape==(20,348) and np.isfinite(a).all()
                arrays[(r['id'],r['seed'],r['history'],r['reference_condition'])]=a
                grouped[(r['group'],r['style'],r['history'],r['reference_condition'])].append(r)
                counts['blocks']+=1
            for group,rows in grouped.items():
                for key in rows[0]['metrics']:
                    np.testing.assert_allclose(probe['metrics']['probe/'+'/'.join(group)+'/'+key],np.mean([r['metrics'][key] for r in rows]))
            assert len(probe['reference_swaps'])==96
            for row in probe['reference_swaps']:
                key=(row['id'],row['seed'],row['history'])
                delta=arrays[(*key,'matched')]-arrays[(*key,'wrong')]
                np.testing.assert_allclose(row['feature_rms'],np.sqrt(np.square(delta).mean()),rtol=1e-5,atol=1e-7)
                np.testing.assert_allclose(row['position_change_m'],np.linalg.norm(delta[:,141:210].reshape(20,23,3),axis=-1).mean(),rtol=1e-5,atol=1e-7)
            blocks[setting]={g:{s:100*probe['metrics'][f'probe/{g}/{s}/matched/matched/exact_joint_error_m']
                                for s in ('Neutral','Zombie')} for g in ('memorized','new_same_clip','new_action')}
            if info['production']:
                report=json.loads((path/'benchmark/report.json').read_text())
                assert report['rollout_count']==len(report['rollouts'])==96
                metrics,_=summarize([],report['rollouts'],report['manifest'])
                assert metrics.keys()==report['metrics'].keys()
                for key in metrics:np.testing.assert_allclose(metrics[key],report['metrics'][key])
                identities={(r['reference_index'],r['seed'],r['command'],r['history']) for r in report['rollouts']}
                expected=set(itertools.product(range(len(report['manifest']['rollouts'])),report['manifest']['seeds'],report['manifest']['commands'],('matched','common')))
                assert identities==expected
                for row in report['rollouts']:
                    label=f'ref{row["reference_index"]}_{row["command"]}_{row["history"]}_seed{row["seed"]}'
                    with np.load(path/'benchmark'/f'{label}.npz') as f:
                        assert f['positions'].shape==(300,23,3)
                        assert all(np.isfinite(f[k]).all() for k in f.files)
                    counts['rollouts']+=1
                benchmarks[setting]=report
            for sub,frames in [('probes',10)]+([('benchmark',150)] if info['production'] else []):
                with Image.open(path/sub/('blocks.gif' if sub=='probes' else 'rollouts.gif')) as im:
                    assert im.n_frames==frames
                counts['gifs']+=1
        decision=select_transfer_setting(benchmarks) if info['production'] else None
        assert decision==result['decision']
        results[name]=dict(decision=decision,exact_block_error_cm=blocks,wandb=result['wandb'])
        if benchmarks:
            prefix='rollout_eval/heldout/common/'
            comparison[name]={setting:{k:r['metrics'][prefix+k] for k in
                ('pose_mean_error_m','position_drift_m','yaw_error_rad','ankle_sliding_proxy_mps')}
                for setting,r in benchmarks.items()}
    assert dict(counts)==dict(blocks=3072,rollouts=768,gifs=24)
    result=dict(validated_counts=dict(counts),models=results,production_comparison=comparison,
                decision='No alternative qualifies on either production checkpoint; retain (+2,-1).',
                caveat='Historical diagnostic proxies; not classifier accuracy, physical contact or author-code reproduction.')
    (root/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    sheet=Image.new('RGB',(1600,800),'white');draw=ImageDraw.Draw(sheet)
    for row,name in enumerate(('control','velocity_003')):
        for col,setting in enumerate(('style_0_past_0','style_2_past_-1')):
            p=root/'results'/name/setting/'benchmark/rollouts.gif'
            with Image.open(p) as im:
                im.seek(75);thumb=im.convert('RGB');thumb.thumbnail((800,370))
            sheet.paste(thumb,(col*800,row*400+25));draw.text((col*800+10,row*400+5),f'{name}: {setting}, frame 75',fill='black')
    sheet.save(root/'production_frames.png')
    print(json.dumps(dict(counts=counts,comparison=comparison),indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--review',required=True)
    analyze(p.parse_args().review)
