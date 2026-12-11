import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch

SPEC = importlib.util.spec_from_file_location('training_campaign', Path(__file__).resolve().parents[1]/'scripts/slurm/training_campaign.py')
campaign = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(campaign)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def campaign_files(tmp_path):
    from walk_like_that.data.amass_protocol import build_protocol
    source = tmp_path/'source'; source.mkdir()
    (source/'code.py').write_text('# frozen')
    dump(source/'source_hashes.json', {'code.py':campaign.digest(source/'code.py')})
    output = tmp_path/'train'; output.mkdir()
    cache = tmp_path/'cache'; cache.mkdir()
    entries=[]
    for i in range(10):
        path=cache/f'{i}.npz';path.write_bytes(b'fixture'+bytes([i]))
        entries.append(dict(path=path.name,sha256=campaign.digest(path),frames=90,
                            sources=[dict(path=f'collection/{i}/motion.npz')]))
    manifest=dict(status='complete',errors=[],entries=entries)
    dump(cache/'manifest.json',manifest)
    partition=build_protocol(manifest,campaign.digest(cache/'manifest.json'))
    dump(source/'amass_protocol.json',partition)
    style=dict(protocol='all100',splits={'train':[dict(filename='train')],
               'test':[dict(filename='test')], 'development':[dict(filename='a'),dict(filename='b')]},
               sampling=dict(training_windows=3),config=dict(diffusion_steps=8,style_min=30,style_max=150))
    dump(source/'data.json',style)
    data=tmp_path/'style.pkl';data.write_bytes(b'style-data')
    base=dict(model={'weight':torch.ones(2)}, optimizer={'state':{0:{'step':torch.tensor(10.),'exp_avg':torch.ones(2)}}},
              config={'epochs':100},objective={'version':'fixture'},joint_protocol={'partition_sha256':campaign.identity(partition),
              'amass_manifest_sha256':campaign.digest(cache/'manifest.json')},
              dataset_sha256=campaign.digest(data),data_protocol_sha256=campaign.identity(style),
              parents=[-1],joint_names=['Hips'],holdout_styles=[],epoch=9,step=10,diagnostic_only=False,
              torch_rng=torch.get_rng_state(),numpy_rng=[],python_rng=[],cuda_rng=[])
    torch.save(base,output/'epoch_0010.pt')
    plan=dict(source=str(source),output=str(output),style_data=str(data),amass_data=str(cache),
              amass_protocol=str(source/'amass_protocol.json'),data_manifest=str(source/'data.json'),
              config=str(source/'config.yaml'),python='/python',total_epochs=100,partition_sha256=campaign.identity(partition),
              initial_checkpoint_sha256=campaign.digest(output/'epoch_0010.pt'),original_start_epoch=10,
              log_root=str(tmp_path),source_hashes_sha256=campaign.digest(source/'source_hashes.json'),
              max_walltime_seconds=172800)
    def epoch(n):
        saved=copy.deepcopy(base);saved.update(epoch=n-1,step=n)
        saved['optimizer']['state'][0]['step']=torch.tensor(float(n))
        torch.save(saved,output/f'epoch_{n:04d}.pt')
        probes=lambda mse:[dict(seed=s,timestep=t,mse=mse) for s in (101,202) for t in (0,7)]
        clips=[dict(path=p,subset=s,mse=.1,reference_length=30,content_start=30,probes=probes(.1))
               for s,paths in partition['development_probes'].items() for p in paths]
        dump(output/f'amass_development/epoch_{n:04d}.json',dict(protocol_sha256=campaign.identity(partition),
              clips=clips,macro_mse=.1,per_subset_mse={s:.1 for s in partition['development_probes']}))
        dump(output/f'development/epoch_{n:04d}.json',dict(data_protocol_sha256=campaign.identity(style),
              macro_mse=.2,per_style=[dict(filename=f,mse=.2,reference_length=30,content_start=30,probes=probes(.2)) for f in ('a','b')]))
        dump(output/f'source_metrics_epoch_{n:04d}.json',dict(amass=dict(samples=3,mse=.1),
              **{'100style':dict(samples=3,mse=.2)}))
    return plan,epoch


def terminal_runner(state='COMPLETED',exit_code='0:0'):
    def run(args):
        if args[0]=='squeue':return ''
        if args[0]=='sacct':return f'123|{state}|{exit_code}|900|\n'
        raise AssertionError(args)
    return run


def test_observe_terminal_validates_checkpoint_and_metrics(campaign_files):
    plan,epoch=campaign_files;epoch(11);epoch(12)
    result=campaign.observe(plan,'123',10,runner=terminal_runner())
    assert result['resume_ready'],result
    assert result['candidate']['epoch']==12 and len(result['epochs'])==2
    assert all(result['checks'].values())
    assert result['checks']['development_probe_membership']
    for row in result['epochs']:
        attestation = row['probe_integrity']
        assert attestation['probes_excluded_from_training']
        for source in ('amass', 'style'):
            assert attestation[source]['expected_ids_sha256'] == attestation[source]['observed_ids_sha256']


def test_active_observation_never_reads_checkpoints(tmp_path):
    result=campaign.observe({'output':str(tmp_path),'log_root':str(tmp_path)},'123',10,
                            runner=lambda args:'123|RUNNING\n')
    assert result['active'] and result['candidate'] is None and result['checks']=={}
    assert campaign.job_status('123',lambda args:'')['job_state']=='UNKNOWN'


def test_timeout_uses_last_complete_epoch_and_rejects_metric_corruption(campaign_files):
    plan,epoch=campaign_files;epoch(11);epoch(12)
    output=Path(plan['output']);(output/'development/epoch_0012.json').unlink()
    result=campaign.observe(plan,'123',10,runner=terminal_runner('TIMEOUT','0:15'))
    assert result['resume_ready'] and result['candidate']['epoch']==11
    assert result['incomplete_epochs']==[12]
    bad=campaign.read(output/'amass_development/epoch_0011.json');bad['macro_mse']=.9
    dump(output/'amass_development/epoch_0011.json',bad)
    result=campaign.observe(plan,'123',10,runner=terminal_runner())
    assert not result['resume_ready'] and result['errors']


def test_failed_job_and_changed_cache_fail_closed(campaign_files):
    plan,epoch=campaign_files;epoch(11)
    result=campaign.observe(plan,'123',10,runner=terminal_runner('FAILED','1:0'))
    assert not result['resume_ready'] and not result['checks']['eligible_terminal_state']
    (Path(plan['amass_data'])/'0.npz').write_bytes(b'changed')
    result=campaign.observe(plan,'123',10,runner=terminal_runner())
    assert not result['resume_ready'] and 'cache file changed' in result['errors'][0]


def test_nonfinite_checkpoint_rejected(campaign_files):
    plan,epoch=campaign_files;epoch(11)
    path=Path(plan['output'])/'epoch_0011.pt';saved=torch.load(path,weights_only=False)
    saved['model']['weight'][0]=float('nan');torch.save(saved,path)
    result=campaign.observe(plan,'123',10,runner=terminal_runner())
    assert not result['resume_ready'] and 'Nonfinite model' in result['errors'][0]


def request(plan):
    path=Path(plan['output'])/'epoch_0011.pt'
    return dict(id='epoch11',reviewed_job='123',reviewed_epoch=11,reviewed_sha256=campaign.digest(path),
                epochs_per_invocation=10,walltime_seconds=86400,after_epoch=10)


def test_submit_idempotent_and_duplicate_checkpoint_rejected(campaign_files):
    plan,epoch=campaign_files;epoch(11);req=request(plan);calls=[]
    def runner(args):
        if args[0]=='sbatch':calls.append(args);return '456\n'
        return terminal_runner()(args)
    first=campaign.submit(plan,req,runner=runner)
    assert first['status']=='SUBMITTED' and first['stop_epoch']==21
    assert campaign.submit(plan,req,runner=runner)==first and len(calls)==1
    with pytest.raises(RuntimeError,match='already has a submission intent'):
        campaign.submit(plan,{**req,'id':'duplicate'},runner=runner)
    script=(Path(plan['log_root'])/'campaign_requests/epoch11/train.slurm').read_text()
    assert '--keep-epoch-checkpoints' in script and '--epochs-per-invocation 10' in script
    assert '--epochs 100' in script and '--resume' in script


def test_ambiguous_submission_never_retried(campaign_files):
    plan,epoch=campaign_files;epoch(11);req=request(plan);calls=[]
    def runner(args):
        if args[0]=='sbatch':calls.append(args);raise TimeoutError('network lost')
        return terminal_runner()(args)
    with pytest.raises(RuntimeError,match='may have occurred'):
        campaign.submit(plan,req,runner=runner)
    with pytest.raises(RuntimeError,match='without confirmed job ID'):
        campaign.submit(plan,req,runner=runner)
    assert len(calls)==1


def test_submission_bounds_and_review_binding(campaign_files):
    plan,epoch=campaign_files;epoch(11);req=request(plan)
    for changed in ({'epochs_per_invocation':90},{'walltime_seconds':172801}):
        with pytest.raises(ValueError,match='exceeds'):
            campaign.submit(plan,{**req,**changed},runner=terminal_runner())
    with pytest.raises(ValueError,match='no longer matches'):
        campaign.submit(plan,{**req,'reviewed_sha256':'wrong'},runner=terminal_runner())
    with pytest.raises(ValueError,match='active'):
        campaign.submit(plan,req,runner=lambda args:'123|RUNNING\n')


def test_completed_job_missing_report_cannot_resume(campaign_files):
    plan,epoch=campaign_files;epoch(11);epoch(12)
    (Path(plan['output'])/'development/epoch_0012.json').unlink()
    result=campaign.observe(plan,'123',10,runner=terminal_runner())
    assert not result['resume_ready'] and 'incomplete epoch' in result['errors'][0]


def test_missing_probe_pair_rejected(campaign_files):
    plan,epoch=campaign_files;epoch(11)
    p=Path(plan['output'])/'amass_development/epoch_0011.json';r=campaign.read(p)
    r['clips'][0]['probes'].pop();dump(p,r)
    result=campaign.observe(plan,'123',10,runner=terminal_runner())
    assert not result['resume_ready'] and 'seed/timestep' in result['errors'][0]


@pytest.mark.parametrize('source,mutation', [
    ('amass', 'training_clip'), ('amass', 'duplicate'), ('amass', 'collection'),
    ('style', 'training_clip'), ('style', 'test_clip'), ('style', 'duplicate'),
])
def test_counts_cannot_hide_wrong_probe_identities(campaign_files, source, mutation):
    plan, epoch = campaign_files; epoch(11)
    output = Path(plan['output'])
    if source == 'amass':
        path = output/'amass_development/epoch_0011.json'
        report = campaign.read(path); rows = report['clips']
        if mutation == 'training_clip':
            rows[0]['path'] = campaign.read(plan['amass_protocol'])['splits']['train'][0]
        elif mutation == 'duplicate':
            rows.append(copy.deepcopy(rows[0]))
        else:
            rows[0]['subset'] = 'wrong_collection'
    else:
        path = output/'development/epoch_0011.json'
        report = campaign.read(path); rows = report['per_style']
        rows[0]['filename'] = {'training_clip':'train', 'test_clip':'test', 'duplicate':'b'}[mutation]
    dump(path, report)
    result = campaign.observe(plan, '123', 10, runner=terminal_runner())
    assert not result['resume_ready'] and result['errors']
    assert not result['checks'].get('development_probe_membership', False)


@pytest.mark.parametrize('source', ['amass', 'style'])
def test_matching_report_cannot_hide_partition_leakage(campaign_files, source):
    plan, epoch = campaign_files; epoch(11)
    partition = campaign.read(plan['amass_protocol'])
    style = campaign.read(plan['data_manifest'])
    if source == 'amass':
        partition['splits']['train'].append(partition['splits']['development'][0])
    else:
        style['splits']['train'].append(style['splits']['development'][0])
    with pytest.raises(ValueError, match='overlapping'):
        campaign.epoch_report(plan['output'], 11, partition, style)


def test_completed_job_reaches_sacct_without_squeue_job_filter():
    def runner(args):
        if args[0]=='squeue':
            assert '--jobs' not in args
            return '999|RUNNING\n'
        return '123|COMPLETED|0:0|1000|\n'
    assert campaign.job_status('123',runner)['job_state']=='COMPLETED'


def test_cli_submit_request_from_stdin(campaign_files,monkeypatch,capsys):
    import io
    import sys
    plan,epoch=campaign_files;epoch(11);req=request(plan)
    path=Path(plan['log_root'])/'plan.json';dump(path,plan)
    monkeypatch.setattr(sys,'stdin',io.StringIO(json.dumps(req)))
    monkeypatch.setattr(sys,'argv',['training_campaign.py','submit','--plan',str(path),'--request','-'])
    def submit(p,r):
        assert p==plan and r==req
        return {'job_id':'456'}
    monkeypatch.setattr(campaign,'submit',submit)
    campaign.main()
    assert json.loads(capsys.readouterr().out)['job_id']=='456'
