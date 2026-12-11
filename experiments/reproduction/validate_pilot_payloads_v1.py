"""Independent frozen-pilot payload audit; run from repository root."""
import hashlib
import itertools
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from walk_like_that.data.reproduction_protocol import json_hash
from walk_like_that.evaluation.reproduction_schedule import cases, commands

base = Path('runs/carc/reproduction_budget_pilot_v1')
root = base / 'payload_validation'
plan = json.loads((base / 'pilot_plan.json').read_text())
snapshot = base / 'snapshot'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
# Validate every frozen scientific file used by this audit against the pilot plan.
for name in ('walk_like_that/evaluation/reproduction_schedule.py', 'walk_like_that/data/reproduction_protocol.py'):
    assert sha(Path(name)) == plan['source_files'][name], name
for name in (plan['schedule'], plan['data_manifest']):
    assert sha(snapshot / name) == plan['source_files'][name], name
schedule = json.loads((snapshot / plan['schedule']).read_text())
protocol = json.loads((snapshot / plan['data_manifest']).read_text())
inv = json.loads((root / 'inventory.json').read_text())
assert set(inv['files']) == {str(p.relative_to(root/'outputs')) for p in (root/'outputs').rglob('*') if p.is_file()}
for name, record in inv['files'].items():
    p = root/'outputs'/name
    assert p.stat().st_size == record['bytes'] and sha(p) == record['sha256'], name
rows = []
for spec in plan['invocations']:
    for case in itertools.islice(cases(schedule, spec['kind']), spec['start'], spec['start']+spec['count']):
        stem = spec['kind']+'/'+case['id']
        report = json.loads((root/'outputs'/(stem+'.json')).read_text())
        assert report['case'] == case
        for key, value in dict(checkpoint_sha256=plan['checkpoint_sha256'], classifier_sha256=plan['classifier_sha256'],
                               schedule_sha256=json_hash(schedule), data_protocol_sha256=json_hash(protocol),
                               rollout_sha256=inv['files'][stem+'.npz']['sha256']).items():
            assert report[key] == value, key
        with np.load(root/'outputs'/(stem+'.npz'), allow_pickle=False) as z:
            a = {k:z[k] for k in z.files}
        for key, value in a.items():
            assert value.dtype.kind != 'O'
            if value.dtype.kind in 'fciu': assert np.isfinite(value).all(), (stem,key)
        n = case['seconds'] * schedule['fps']; j = len(a['parents'])
        assert a['features'].shape == (n,15*j+3)
        assert a['offsets'].shape == (j,3) and a['joint_names'].shape == (j,)
        assert a['fps'] == schedule['fps'] and a['style_name'] == case['style']
        for key in ('desired','conditioned','command_trajectory','commands','user_commands'):
            assert a[key].shape == (n,3), key
        np.testing.assert_array_equal(a['user_commands'], commands(schedule,case))
        starts = a['condition_call_start']; ends = np.r_[starts[1:], n]; calls=len(starts)
        assert starts.dtype.kind in 'iu' and starts[0] == 0 and np.all(ends>starts)
        assert a['condition_local'].shape == (calls,20,4) and a['condition_anchor'].shape == (calls,3)
        max_local = max_world = 0.
        for idx, (s,e) in enumerate(zip(starts,ends)):
            stride = min(17,n-s)
            changes = np.flatnonzero(np.any(a['user_commands'][s+1:min(s+18,n)] != a['user_commands'][s],axis=1))+1
            if len(changes): stride=min(stride,max(10,int(changes[0])))
            if 'switch_frame' in case and s < case['switch_frame']:stride=min(stride,case['switch_frame']-s)
            assert e-s == stride
            future = a['user_commands'][s:min(s+20,n)].copy()
            if len(future)<20:future=np.concatenate([future,np.repeat(future[-1:],20-len(future),axis=0)])
            future += a['commands'][s]-future[0].copy()
            np.testing.assert_allclose(future[:e-s], a['commands'][s:e],rtol=0,atol=2e-6)
            xy=np.zeros(2);yaw=0.;local=[]
            for cmd in future:
                c,t=np.cos(yaw),np.sin(yaw)
                xy += np.array([c*cmd[0]-t*cmd[1],t*cmd[0]+c*cmd[1]])/30
                yaw += float(cmd[2])/30
                local.append([*xy,np.sin(yaw),np.cos(yaw)])
            local=np.asarray(local)
            max_local=max(max_local,float(np.max(np.abs(local-a['condition_local'][idx]))))
            np.testing.assert_allclose(local,a['condition_local'][idx],rtol=0,atol=2e-5)
            anchor=a['condition_anchor'][idx];c,t=np.cos(anchor[2]),np.sin(anchor[2])
            world=local[:e-s,:2] @ np.array([[c,t],[-t,c]]) + anchor[:2]
            angle=anchor[2]+np.arctan2(local[:e-s,2],local[:e-s,3]);angle=np.arctan2(np.sin(angle),np.cos(angle))
            target=np.column_stack((world,angle))
            max_world=max(max_world,float(np.max(np.abs(target-a['conditioned'][s:e]))))
            np.testing.assert_allclose(target,a['conditioned'][s:e],rtol=0,atol=2e-5)
            if s: np.testing.assert_array_equal(anchor[:2],a['features'][s-1,:2])
        row=dict(id=case['id'],frames=n,features=list(a['features'].shape),calls=calls,
                 max_condition_local_abs_error=max_local,max_condition_world_abs_error=max_world)
        if 'switch_frame' in case:
            switch=case['switch_frame'];assert switch==150 and switch in starts
            expected=np.r_[np.full(switch,schedule['styles'].index(case['source_style'])),np.full(n-switch,schedule['styles'].index(case['style']))]
            np.testing.assert_array_equal(a['style_labels'],expected)
            labels=np.asarray(report['predicted_post_switch_labels']);assert labels.shape==((n-switch)//8,)
            assert np.all((labels>=0)&(labels<len(schedule['styles'])))
            hits=np.flatnonzero(labels==schedule['styles'].index(case['style']))
            expected_score=dict(success=bool(len(hits)),first_success_seconds=(int(hits[0])+1)*8/30 if len(hits) else None,
                post_switch_accuracy=float(np.mean(labels==schedule['styles'].index(case['style']))),windows=len(labels),switch_frame=150,window_frames=8)
            assert report['transition']==expected_score
            row['transition']=expected_score
        rows.append(row)
assert len(rows)==6
result=dict(checked_at=datetime.now(timezone.utc).isoformat(),status='passed',files_verified=len(inv['files']),
    bytes_verified=sum(v['bytes'] for v in inv['files'].values()),cases=rows,
    limits=['Classifier predictions were not rerun from weights.', 'Recorded style labels and call boundary verify metadata, not latent values.',
            'No motion quality or paper-score equivalence claim; only one style and one ordered pair.',
            'Full scoring coverage/memory and orchestration/prelaunch checks remain pending.'])
(root/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps(result,indent=2))
