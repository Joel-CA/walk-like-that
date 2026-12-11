import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ASSETS=Path(__file__).resolve().parents[1]/'scripts/reproduction_loop'
sys.path.insert(0,str(ASSETS))
spec=importlib.util.spec_from_file_location('training_supervisor',ASSETS/'training_supervisor.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)


def fixture(tmp_path, epoch=20):
    baseline=tmp_path/'baseline.json';baseline.write_text(json.dumps({'training':{'epochs':[]}}))
    plan=dict(total_epochs=100,max_walltime_seconds=172800,initial_seconds_per_epoch=4500,baseline_evidence=str(baseline))
    state=dict(job_id='123',reviewed_epoch=10,phase='MONITOR')
    obs=dict(job_id='123',active=False,job_state='COMPLETED',exit_code='0:0',elapsed_seconds=50000,
             checks={k:True for k in s.REQUIRED_CHECKS},resume_ready=True,errors=[],epochs=[],
             candidate=dict(epoch=epoch,sha256='abc',step=epoch*18754))
    review=dict(decision='continue',reviewed_job='123',epoch=epoch,checkpoint_sha256='abc',allow_max_walltime=True,reasoning='Verified',concerns=[])
    args=SimpleNamespace(account_limits=False,poll_seconds=1800)
    return plan,state,obs,review,args


def test_matching_codex_review_allows_bounded_max_allocation(tmp_path):
    plan,state,obs,review,_=fixture(tmp_path)
    r=s.continuation_request(obs,review,state,plan)
    assert r['walltime_seconds']==172800 and r['epochs_per_invocation']==33
    assert r['after_epoch']==10 and r['reviewed_epoch']==20
    review['allow_max_walltime']=False
    r=s.continuation_request(obs,review,state,plan)
    assert r['epochs_per_invocation']==10 and r['walltime_seconds']==86400


@pytest.mark.parametrize('change', ['active','failed','hash','job','checks','missing_check','missing_membership','not_ready','bad_exit','progress','early_complete'])
def test_review_cannot_override_integrity(tmp_path,change):
    plan,state,obs,review,_=fixture(tmp_path)
    if change=='active':obs['active']=True
    if change=='failed':obs['job_state']='FAILED'
    if change=='hash':review['checkpoint_sha256']='stale'
    if change=='job':review['reviewed_job']='999'
    if change=='checks':obs['checks']['checkpoint']=False
    if change=='missing_check':del obs['checks']['input_hashes']
    if change=='missing_membership':del obs['checks']['development_probe_membership']
    if change=='not_ready':obs['resume_ready']=False
    if change=='bad_exit':obs['exit_code']='1:0'
    if change=='progress':obs['candidate']['epoch']=10
    if change=='early_complete':review['decision']='complete'
    with pytest.raises(ValueError):s.continuation_request(obs,review,state,plan)


def test_final_epoch_requires_codex_complete(tmp_path):
    plan,state,obs,review,_=fixture(tmp_path,100)
    review['decision']='complete'
    assert s.continuation_request(obs,review,state,plan) is None
    review['decision']='continue'
    with pytest.raises(ValueError):s.continuation_request(obs,review,state,plan)


def test_active_monitor_only_uses_gemini_and_cannot_submit(tmp_path):
    plan,state,obs,review,args=fixture(tmp_path);obs.update(active=True,job_state='RUNNING',candidate=None)
    agents=[]
    def agent(name,*rest):agents.append(name);return {'summary':'healthy','alert':False}
    def remote(plan,arguments,payload=None):
        assert arguments[0]=='observe';return obs
    s.cycle(state,plan,tmp_path,args,remote=remote,agent_call=agent)
    assert agents==['gemini'] and state['phase']=='MONITOR' and 'request' not in state


def test_terminal_requires_codex_then_separate_durable_submit(tmp_path):
    plan,state,obs,review,args=fixture(tmp_path);calls=[]
    def agent(name,*rest):assert name=='codex';return review
    def remote(plan,arguments,payload=None):
        calls.append(arguments[0])
        if arguments[0]=='observe':return obs
        assert json.loads(payload)['reviewed_sha256']=='abc'
        assert json.load(open(tmp_path/'state.json'))['phase']=='SUBMIT'
        return {'job_id':'456','status':'SUBMITTED'}
    s.cycle(state,plan,tmp_path,args,remote=remote,agent_call=agent)
    assert calls==['observe'] and state['phase']=='SUBMIT'
    s.cycle(state,plan,tmp_path,args,remote=remote,agent_call=agent)
    assert calls==['observe','submit'] and state['phase']=='MONITOR' and state['job_id']=='456'


def test_codex_quota_never_falls_back_to_gemini(tmp_path,monkeypatch):
    import account_limits
    plan,state,obs,review,args=fixture(tmp_path)
    args.account_limits=True;args.codex_bin='codex';args.quota_bucket='codex';args.reserve_percent=5
    monkeypatch.setattr(account_limits,'read_limits',lambda _: {})
    monkeypatch.setattr(account_limits,'decision',lambda *a: {'wake_at':s.time.time()+3600})
    def forbidden(*a):raise AssertionError('No model should run while Codex quota is exhausted')
    s.cycle(state,plan,tmp_path,args,remote=lambda *a:obs,agent_call=forbidden)
    assert state['phase']=='REVIEW' and 'request' not in state
    assert 'no Gemini substitution' in state['wait_reason']


def test_hold_has_no_submission(tmp_path):
    plan,state,obs,review,args=fixture(tmp_path);review['decision']='hold'
    s.cycle(state,plan,tmp_path,args,remote=lambda *a:obs,agent_call=lambda *a:review)
    assert state['phase']=='HUMAN' and 'request' not in state


def test_monitor_schema_rejects_fake_approval():
    with pytest.raises(ValueError):s.validate_agent_result('gemini',{'summary':'pass','alert':False,'approve':True})


@pytest.mark.parametrize('error', [RuntimeError('authentication failed https://login.invalid/?code=private'),
                                 FileNotFoundError('agy missing'), s.subprocess.TimeoutExpired('agy', 120),
                                 ValueError('Invalid Gemini monitoring result')])
def test_monitor_outage_keeps_polling_and_recovers(tmp_path, error):
    plan,state,obs,review,args=fixture(tmp_path)
    obs.update(active=True,job_state='RUNNING',candidate=None)
    state['last_monitor']={'summary':'stale prior job', 'alert':False}
    def failing(name,*rest):
        assert name=='gemini'
        raise error
    for _ in range(4):
        s.cycle(state,plan,tmp_path,args,remote=lambda *a:obs,agent_call=failing)
        assert state['phase']=='MONITOR' and 'request' not in state
    assert state['monitor_health']['consecutive_failures']==4
    assert not state['monitor_health']['available']
    assert state['last_monitor_agent']=='controller' and state['last_monitor_job_id']=='123'
    assert 'scheduler-only' in state['last_monitor']['summary']
    assert 'private' not in json.dumps(state)
    s.cycle(state,plan,tmp_path,args,remote=lambda *a:obs,
            agent_call=lambda *a:dict(summary='Recovered',alert=False))
    assert state['monitor_health']==dict(available=True,consecutive_failures=0)
    assert state['last_monitor_agent']=='gemini'


@pytest.mark.parametrize('status,log', [('UNKNOWN',''),('RUNNING','Traceback (most recent call last):')])
def test_monitor_fallback_does_not_hide_suspicious_observations(tmp_path,status,log):
    plan,state,obs,review,args=fixture(tmp_path)
    obs.update(active=True,job_state=status,log_tail=log,candidate=None)
    def failing(*a):raise RuntimeError('authentication required')
    s.cycle(state,plan,tmp_path,args,remote=lambda *a:obs,agent_call=failing)
    assert state['phase']=='REVIEW' and 'request' not in state


def test_monitor_outage_cannot_bypass_terminal_codex_review(tmp_path):
    plan,state,obs,review,args=fixture(tmp_path)
    state['monitor_health']=dict(available=False,consecutive_failures=10)
    names=[]
    def failing(name,*rest):
        names.append(name)
        raise RuntimeError('review unavailable')
    with pytest.raises(RuntimeError,match='review unavailable'):
        s.cycle(state,plan,tmp_path,args,remote=lambda *a:obs,agent_call=failing)
    assert names==['codex'] and state['phase']=='REVIEW' and 'request' not in state


def test_monitor_has_separate_bounded_timeout(tmp_path,monkeypatch):
    args=SimpleNamespace(agy_bin='agy',gemini_model='gemini',action_timeout=1800,monitor_timeout=120)
    def invoke(command,prompt,directory,timeout):
        assert timeout==120
        raise s.subprocess.TimeoutExpired('agy',timeout)
    monkeypatch.setattr(s,'invoke',invoke)
    with pytest.raises(s.subprocess.TimeoutExpired):
        s.call_agent('gemini','monitor',tmp_path/'agent',args)
