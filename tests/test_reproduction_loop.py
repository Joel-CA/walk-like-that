import importlib.util
import json
from pathlib import Path
import sys
import time

import pytest

spec=importlib.util.spec_from_file_location('supervisor',Path(__file__).parents[1]/'scripts/reproduction_loop/supervisor.py')
supervisor=importlib.util.module_from_spec(spec);spec.loader.exec_module(supervisor)


def test_status_prefers_campaign_and_distinguishes_saved_phase_from_process(tmp_path):
    import fcntl
    legacy=tmp_path/'runs/reproduction_loop';legacy.mkdir(parents=True)
    campaign=tmp_path/'runs/training_campaign';campaign.mkdir()
    (legacy/'state.json').write_text(json.dumps({'status':'HUMAN'}))
    (legacy/'STOP').touch()
    (campaign/'state.json').write_text(json.dumps({'phase':'MONITOR','job_id':'123'}))
    with (campaign/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=supervisor.status_report(tmp_path)
        assert status['controller']=='campaign' and status['status']=='MONITOR'
        assert status['controller_running'] and status['job_id']=='123'
    assert not supervisor.status_report(tmp_path)['controller_running']
    assert supervisor.status_report(tmp_path,'legacy')['status']=='HUMAN'
    assert supervisor.status_report(tmp_path,'legacy')['stop_requested']


def test_status_without_campaign_preserves_legacy(tmp_path):
    legacy=tmp_path/'runs/reproduction_loop';legacy.mkdir(parents=True)
    (legacy/'state.json').write_text(json.dumps({'status':'WAIT'}))
    assert supervisor.status_report(tmp_path)['controller']=='legacy'
    assert supervisor.status_report(tmp_path)['status']=='WAIT'


def test_usage_does_not_double_count_cache_or_reasoning(tmp_path):
    events=tmp_path/'events';err=tmp_path/'err';err.write_text('')
    events.write_text('\n'.join(json.dumps(e) for e in [
        {'type':'turn.completed','usage':{'input_tokens':100,'cached_input_tokens':90,'output_tokens':20,'reasoning_output_tokens':10}},
        {'type':'turn.completed','usage':{'input_tokens':50,'output_tokens':5}}]))
    assert supervisor.usage_and_errors(events,err)[0]==175
    events.write_text('{partial')
    assert supervisor.usage_and_errors(events,err)[0] is None


def test_rate_retry_and_terminal_failures(tmp_path):
    events=tmp_path/'events';err=tmp_path/'err';err.write_text('')
    events.write_text(json.dumps({'type':'error','error':{'message':'rate limit','retry_after_seconds':3600}}))
    used,error,delay=supervisor.usage_and_errors(events,err)
    assert used is None and delay==3600 and supervisor.failure_kind(error)=='rate'
    assert supervisor.failure_kind('429 insufficient_quota billing')=='human'
    assert supervisor.failure_kind('authentication failed')=='human'


def test_human_reply_is_scoped_and_completion_explicit():
    state={};supervisor.pause(state,'Inspect evidence',completion=True)
    with pytest.raises(ValueError):supervisor.apply_reply(state,{'request_id':'old','text':'yes'})
    supervisor.apply_reply(state,{'request_id':state['request_id'],'text':'Need more tests'})
    assert state['status']=='READY'
    supervisor.pause(state,'Inspect evidence',completion=True)
    supervisor.apply_reply(state,{'request_id':state['request_id'],'text':'ACCEPT COMPLETION'})
    assert state['status']=='COMPLETE'


def test_result_validation():
    result=dict(status='WAIT',summary='training',context='x'*5000,next_action='check sacct',evidence=[],question='',wait_seconds=900)
    assert len(supervisor.validate_result(result)['context'])==4000
    with pytest.raises(ValueError):supervisor.validate_result({**result,'status':'HUMAN'})


def test_one_action_supervisor_with_fake_cli(tmp_path,monkeypatch):
    root=tmp_path/'repo';root.mkdir();directory=root/'runs/reproduction_loop';directory.mkdir(parents=True)
    monkeypatch.setattr(supervisor,'ROOT',root)
    def fake(command,prompt,action,timeout):
        assert '--approve-for-me' in command and '--dangerously-bypass-approvals-and-sandbox' not in command
        assert 'ONE micro-action' in prompt
        (action/'events.jsonl').write_text(json.dumps({'type':'turn.completed','usage':{'input_tokens':100,'output_tokens':20}}))
        (action/'stderr.log').write_text('')
        (action/'result.json').write_text(json.dumps(dict(status='WAIT',summary='job running',context='job 123',next_action='check job',evidence=['receipt.json'],question='',wait_seconds=900)))
        return 0
    monkeypatch.setattr(supervisor,'invoke',fake)
    from argparse import Namespace
    supervisor.run(Namespace(token_budget=1000,window_seconds=3600,action_timeout=10,max_actions=1,model=None),directory)
    state=json.loads((directory/'state.json').read_text())
    assert state['tokens']==120 and state['status']=='WAIT' and state['inflight'] is None
    assert 'job running' in (root/'REPRODUCTION_ACTIONS.md').read_text()


def test_timeout_terminates_local_process(tmp_path,monkeypatch):
    import subprocess
    monkeypatch.setattr(supervisor,'ROOT',tmp_path)
    with pytest.raises(subprocess.TimeoutExpired):
        supervisor.invoke([sys.executable,'-c','import time; time.sleep(30)'],'',tmp_path,.05)


def test_missing_binary_returns_in_one_action_mode_and_records_zero_usage(tmp_path,monkeypatch):
    from argparse import Namespace
    root=tmp_path/'repo';root.mkdir();directory=root/'runs/reproduction_loop';directory.mkdir(parents=True)
    monkeypatch.setattr(supervisor,'ROOT',root)
    args=Namespace(token_budget=1000,window_seconds=3600,action_timeout=10,max_actions=1,
                   model=None,codex_bin=str(tmp_path/'nonexistent-codex'))
    supervisor.run(args,directory)
    state=json.loads((directory/'state.json').read_text())
    assert state['status']=='HUMAN' and state['inflight'] is None and state['tokens']==0
    assert json.loads((directory/'ledger.jsonl').read_text())['usage_tokens']==0
    # A bounded invocation against an existing human question also returns.
    supervisor.run(args,directory)


def test_account_mode_migrates_old_local_wait_without_dropping_feedback(tmp_path,monkeypatch):
    import time
    from argparse import Namespace
    from types import SimpleNamespace
    root=tmp_path/'repo';root.mkdir();directory=root/'runs/reproduction_loop';directory.mkdir(parents=True)
    monkeypatch.setattr(supervisor,'ROOT',root)
    start=time.time()
    feedback={'question':'SSH recovery','answer':'Reconcile existing jobs only'}
    supervisor.write_json(directory/'state.json',dict(status='WAIT',context='',next_action='check jobs',
        wake_at=start+3600,window_start=start,tokens=226178,retries=0,feedback=feedback,inflight=None))
    checked=[]
    def read(binary):checked.append(binary);return {}
    monkeypatch.setitem(sys.modules,'account_limits',SimpleNamespace(read_limits=read,
        decision=lambda *args:dict(wake_at=0,windows=[{'remaining_percent':45}]),))
    def fake(command,prompt,action,timeout):
        assert 'Reconcile existing jobs only' in prompt and 'remaining_percent' in prompt
        (action/'events.jsonl').write_text(json.dumps({'type':'turn.completed','usage':{'input_tokens':10,'output_tokens':5}}))
        (action/'stderr.log').write_text('')
        (action/'result.json').write_text(json.dumps(dict(status='READY',summary='checked',context='ok',next_action='wait',evidence=[],question='',wait_seconds=0)))
        return 0
    monkeypatch.setattr(supervisor,'invoke',fake)
    supervisor.run(Namespace(token_budget=0,window_seconds=3600,action_timeout=10,max_actions=1,
        model=None,codex_bin='fake',account_limits=True,quota_bucket='codex',reserve_percent=5),directory)
    state=json.loads((directory/'state.json').read_text())
    assert checked==['fake'] and state['status']=='READY' and state['tokens']==226193


def test_timeout_gets_one_recovery_then_human_and_preserves_feedback(tmp_path,monkeypatch):
    import subprocess
    from argparse import Namespace
    root=tmp_path/'repo';root.mkdir();directory=root/'runs/reproduction_loop';directory.mkdir(parents=True)
    monkeypatch.setattr(supervisor,'ROOT',root)
    calls=[]
    def timeout(command,prompt,action,limit):
        calls.append(prompt)
        (action/'events.jsonl').write_text(json.dumps({'type':'item.completed','item':{'type':'command_execution','id':'one','exit_code':0}})+'\n{partial')
        (action/'stderr.log').write_text('')
        raise subprocess.TimeoutExpired(command,limit)
    monkeypatch.setattr(supervisor,'invoke',timeout)
    args=Namespace(token_budget=0,window_seconds=3600,action_timeout=10,max_actions=1,model=None)
    supervisor.run(args,directory)
    state=json.loads((directory/'state.json').read_text())
    assert state['status']=='READY' and state['timeout_recovery']['last_completed_item']['exit_code']==0
    # Restart cannot reset the single recovery allowance.
    supervisor.run(args,directory)
    state=json.loads((directory/'state.json').read_text())
    assert state['status']=='HUMAN' and 'also timed out' in state['question']
    assert 'RECOVERY ONLY' in calls[1]
    supervisor.run(args,directory)
    assert len(calls)==2


def test_recovery_checks_quota_and_clears_after_success(tmp_path,monkeypatch):
    import time
    from argparse import Namespace
    from types import SimpleNamespace
    root=tmp_path/'repo';root.mkdir();directory=root/'runs/reproduction_loop';directory.mkdir(parents=True)
    monkeypatch.setattr(supervisor,'ROOT',root)
    state=dict(status='READY',context='old',next_action='recover',wake_at=0,window_start=time.time(),
        tokens=0,retries=0,feedback={'answer':'existing scope'},inflight=None,timeout_recovery={'artifacts':'old-action'})
    supervisor.write_json(directory/'state.json',state)
    checked=[]
    monkeypatch.setitem(sys.modules,'account_limits',SimpleNamespace(read_limits=lambda binary:checked.append(binary),
        decision=lambda *args:dict(wake_at=0)))
    def fake(command,prompt,action,limit):
        assert checked==['fake'] and 'RECOVERY ONLY' in prompt and 'existing scope' in prompt
        (action/'events.jsonl').write_text(json.dumps({'type':'turn.completed','usage':{'input_tokens':10,'output_tokens':5}}))
        (action/'stderr.log').write_text('')
        (action/'result.json').write_text(json.dumps(dict(status='READY',summary='reconciled',context='verified',
            next_action='request scientific decision',evidence=[],question='',wait_seconds=0)))
        return 0
    monkeypatch.setattr(supervisor,'invoke',fake)
    supervisor.run(Namespace(token_budget=0,window_seconds=3600,action_timeout=10,max_actions=1,model=None,
        account_limits=True,codex_bin='fake',quota_bucket='codex',reserve_percent=5),directory)
    state=json.loads((directory/'state.json').read_text())
    assert state['status']=='READY' and 'timeout_recovery' not in state


def test_is_complex_research_task():
    routine_actions = [
        'Submit generation_01 using reproduction_coordinator.py',
        'Check squeue -u cluster-user and tail -n 15 of REPRODUCTION_ACTIONS.md',
        'Synchronize the two progress documents using approved Git escalation',
        'Verify shard-00 payload hashes against the inventory',
        'Wait 900 seconds for Slurm job 13464898 to complete',
        'Recover interrupted action from actions/20261027T003035',
        '',
        None,
    ]
    for action in routine_actions:
        assert not supervisor.is_complex_research_task(action), f"Expected routine for: {action}"

    complex_actions = [
        'Derive new loss formulation for style classifier',
        'Adapt novel classifier architecture to latent space',
        'Investigate divergence hypothesis in training ablation',
        'Re-train model with physics tracking derivation and hyperparameter optimization',
        'Conduct theoretical analysis and math derivation for transition penalty',
    ]
    for action in complex_actions:
        assert supervisor.is_complex_research_task(action), f"Expected complex research for: {action}"


def test_select_agent_routing(tmp_path):
    fake_agy = tmp_path / 'agy'
    fake_agy.touch()
    from argparse import Namespace

    # Explicit modes
    assert supervisor.select_agent({}, Namespace(agent_mode='gemini')) == 'gemini'
    assert supervisor.select_agent({}, Namespace(agent_mode='codex')) == 'codex'

    # Auto mode with routine task
    state_routine = {'next_action': 'Submit generation_01 using reproduction_coordinator.py'}
    args_auto = Namespace(agent_mode='auto', agy_bin=str(fake_agy))
    assert supervisor.select_agent(state_routine, args_auto, quota_exhausted=False) == 'gemini'
    assert supervisor.select_agent(state_routine, args_auto, quota_exhausted=True) == 'gemini'

    # Auto mode with complex research task
    state_complex = {'next_action': 'Derive new loss formulation for style classifier'}
    # If quota not exhausted, complex task routes to codex (GPT Astra)
    assert supervisor.select_agent(state_complex, args_auto, quota_exhausted=False) == 'codex'
    # If quota exhausted, complex task prompts for human choice
    assert supervisor.select_agent(state_complex, args_auto, quota_exhausted=True) == 'human_choice'
    # If human choices provided via feedback:
    assert supervisor.select_agent({**state_complex, 'feedback': {'answer': 'default to gemini'}}, args_auto, quota_exhausted=True) == 'gemini'
    assert supervisor.select_agent({**state_complex, 'feedback': {'answer': 'wait for codex'}}, args_auto, quota_exhausted=True) == 'wait_codex'

    # Auto mode when agy binary missing falls back to codex
    args_no_agy = Namespace(agent_mode='auto', agy_bin=str(tmp_path / 'missing-agy'))
    assert supervisor.select_agent(state_routine, args_no_agy, quota_exhausted=False) == 'codex'


def test_gemini_agent_execution_in_supervisor(tmp_path, monkeypatch):
    from argparse import Namespace
    root = tmp_path / 'repo'
    root.mkdir()
    directory = root / 'runs/reproduction_loop'
    directory.mkdir(parents=True)
    monkeypatch.setattr(supervisor, 'ROOT', root)
    fake_agy = tmp_path / 'bin/agy'
    fake_agy.parent.mkdir(parents=True)
    fake_agy.touch()

    calls = []
    def fake_invoke(command, prompt, action_dir, timeout):
        calls.append(command)
        assert any('agy' in Path(str(c)).name for c in command[:1])
        assert '--model' in command and 'gemini-3.8-flash-high' in command
        assert '--json-schema' in command
        (action_dir / 'events.jsonl').write_text(json.dumps({
            'type': 'turn.completed',
            'usage': {'input_tokens': 1200, 'output_tokens': 300}
        }))
        (action_dir / 'stderr.log').write_text('')
        (action_dir / 'result.json').write_text(json.dumps({
            'status': 'READY',
            'summary': 'Submitted generation_01 job 13465000',
            'context': 'Shard 01 running',
            'next_action': 'Check squeue -u cluster-user',
            'evidence': ['job_13465000.txt'],
            'question': '',
            'wait_seconds': 0
        }))
        return 0

    monkeypatch.setattr(supervisor, 'invoke', fake_invoke)
    args = Namespace(
        token_budget=1000, window_seconds=3600, action_timeout=10, max_actions=1,
        agent_mode='auto', agy_bin=str(fake_agy), gemini_model='gemini-3.8-flash-high',
        gemini_effort='high', codex_bin='codex', account_limits=False, model=None
    )
    supervisor.run(args, directory)
    state = json.loads((directory / 'state.json').read_text())
    assert state['status'] == 'READY'
    assert state['tokens'] == 1500
    ledger = json.loads((directory / 'ledger.jsonl').read_text())
    assert ledger['agent'] == 'gemini'
    assert 'Submitted generation_01' in (root / 'REPRODUCTION_ACTIONS.md').read_text()


def test_codex_failure_on_complex_task_asks_for_human_choice(tmp_path, monkeypatch):
    from argparse import Namespace
    root = tmp_path / 'repo'
    root.mkdir()
    directory = root / 'runs/reproduction_loop'
    directory.mkdir(parents=True)
    monkeypatch.setattr(supervisor, 'ROOT', root)
    fake_agy = tmp_path / 'bin/agy'
    fake_agy.parent.mkdir(parents=True)
    fake_agy.touch()

    # Complex research task so it initially selects codex
    state = dict(status='READY', context='', next_action='Derive new loss formulation for classifier',
                 wake_at=0, window_start=time.time(), tokens=0, retries=0, feedback=None, inflight=None)
    supervisor.write_json(directory / 'state.json', state)

    def failing_codex(command, prompt, action_dir, timeout):
        # Simulate Codex token exhaustion / exit code 1
        (action_dir / 'events.jsonl').write_text(json.dumps({
            'type': 'error',
            'message': 'Incomplete response returned, reason: max_output_tokens'
        }))
        (action_dir / 'stderr.log').write_text('Quota exhausted')
        return 1

    monkeypatch.setattr(supervisor, 'invoke', failing_codex)
    args = Namespace(
        token_budget=0, window_seconds=3600, action_timeout=10, max_actions=1,
        agent_mode='auto', agy_bin=str(fake_agy), gemini_model='gemini-3.8-flash-high',
        gemini_effort='high', codex_bin='codex', account_limits=False, model=None
    )
    supervisor.run(args, directory)
    state = json.loads((directory / 'state.json').read_text())
    # Crucial: On a complex research task, Codex failure pauses for human choice!
    assert state['status'] == 'HUMAN'
    assert "Reply 'wait' to wait for Codex" in state['question']
    assert "'gemini' to default to Gemini 3.8 Flash High" in state['question']


def test_codex_failure_on_routine_task_automatically_falls_back_to_gemini(tmp_path, monkeypatch):
    from argparse import Namespace
    root = tmp_path / 'repo'
    root.mkdir()
    directory = root / 'runs/reproduction_loop'
    directory.mkdir(parents=True)
    monkeypatch.setattr(supervisor, 'ROOT', root)
    fake_agy = tmp_path / 'bin/agy'
    fake_agy.parent.mkdir(parents=True)
    fake_agy.touch()

    # Routine task with forced codex invocation that fails
    state = dict(status='READY', context='', next_action='Submit generation_01 using reproduction_coordinator.py',
                 wake_at=0, window_start=time.time(), tokens=0, retries=0, feedback=None, inflight=None)
    supervisor.write_json(directory / 'state.json', state)

    # Mock select_agent to return codex for this single action so we test fallback on failure
    orig_select = supervisor.select_agent
    monkeypatch.setattr(supervisor, 'select_agent', lambda *args, **kwargs: 'codex')

    def failing_codex(command, prompt, action_dir, timeout):
        (action_dir / 'events.jsonl').write_text(json.dumps({
            'type': 'error',
            'message': 'Rate limit'
        }))
        (action_dir / 'stderr.log').write_text('Rate limit')
        return 1

    monkeypatch.setattr(supervisor, 'invoke', failing_codex)
    args = Namespace(
        token_budget=0, window_seconds=3600, action_timeout=10, max_actions=1,
        agent_mode='auto', agy_bin=str(fake_agy), gemini_model='gemini-3.8-flash-high',
        gemini_effort='high', codex_bin='codex', account_limits=False, model=None
    )
    supervisor.run(args, directory)
    state = json.loads((directory / 'state.json').read_text())
    assert state['status'] == 'READY'
    assert 'Gemini 3.8 Flash High' in state['next_action']


def test_proactive_complex_task_quota_exhaustion_asks_for_human_choice(tmp_path, monkeypatch):
    from argparse import Namespace
    from types import SimpleNamespace
    root = tmp_path / 'repo'
    root.mkdir()
    directory = root / 'runs/reproduction_loop'
    directory.mkdir(parents=True)
    monkeypatch.setattr(supervisor, 'ROOT', root)
    fake_agy = tmp_path / 'bin/agy'
    fake_agy.parent.mkdir(parents=True)
    fake_agy.touch()

    state = dict(status='READY', context='', next_action='Derive new loss formulation for classifier',
                 wake_at=0, window_start=time.time(), tokens=0, retries=0, feedback=None, inflight=None)
    supervisor.write_json(directory / 'state.json', state)

    # Mock account_limits reporting quota exhausted (wake_at > 0)
    monkeypatch.setitem(sys.modules, 'account_limits', SimpleNamespace(
        read_limits=lambda binary: {},
        decision=lambda *args: dict(wake_at=time.time() + 1800, windows=[{'remaining_percent': 0}])
    ))

    args = Namespace(
        token_budget=0, window_seconds=3600, action_timeout=10, max_actions=1,
        agent_mode='auto', agy_bin=str(fake_agy), gemini_model='gemini-3.8-flash-high',
        gemini_effort='high', codex_bin='codex', account_limits=True, quota_bucket='codex',
        reserve_percent=5, model=None
    )
    supervisor.run(args, directory)
    state = json.loads((directory / 'state.json').read_text())
    assert state['status'] == 'HUMAN'
    assert 'would route to Codex, but Codex quota is exhausted' in state['question']
    assert "Reply 'wait' to wait for Codex quota reset, or 'gemini' to default to Gemini 3.8 Flash High." in state['question']

