import importlib.util
import json
from pathlib import Path
from argparse import Namespace

import pytest

BASE = Path(__file__).parents[1]/'scripts/reproduction_loop'
def module(name):
    spec = importlib.util.spec_from_file_location(name, BASE/(name+'.py'))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

telegram = module('telegram_notify')
supervisor = module('supervisor')

@pytest.fixture
def config(tmp_path):
    path = tmp_path/'config.json'
    path.write_text(json.dumps(dict(token='secret',chat_id=123,user_id=123)))
    path.chmod(0o600)
    return path

def reply():
    return dict(update_id=9,message=dict(message_id=20,date=101,text='Proceed with option A',
        chat=dict(id=123,type='private'), **{'from':dict(id=123,is_bot=False)},
        reply_to_message=dict(message_id=10)))

def test_private_configuration(config):
    assert telegram.load_config(config)['chat_id']==123
    config.chmod(0o644)
    with pytest.raises(ValueError): telegram.load_config(config)

@pytest.mark.parametrize('change', ['chat','sender','group','stale','forward','unbound','old_date'])
def test_rejects_untrusted_or_unbound_reply(change):
    update=reply();message=update['message']
    if change=='chat': message['chat']['id']=456
    if change=='sender': message['from']['id']=456
    if change=='group': message['chat']['type']='group'
    if change=='stale': message['reply_to_message']['message_id']=1
    if change=='forward': message['forward_origin']={}
    if change=='unbound': del message['reply_to_message']
    if change=='old_date': message['date']=1
    assert telegram.accepted_reply(update,dict(chat_id=123,user_id=123),
        dict(message_id=10,sent_at=100,allow_reply=True)) is None

def test_notification_restart_dedup_and_reply(config,tmp_path,monkeypatch):
    calls=[];updates=[]
    def api(token,method,payload):
        calls.append(method)
        return dict(message_id=10,date=100) if method=='sendMessage' else updates
    monkeypatch.setattr(telegram,'api',api)
    state=dict(status='HUMAN',request_id='request1',question='Choose A or B')
    telegram.Telegram(config).tick(state,tmp_path,supervisor.write_json,supervisor.queue_reply)
    updates.append(reply())
    telegram.Telegram(config).tick(state,tmp_path,supervisor.write_json,supervisor.queue_reply)
    assert calls.count('sendMessage')==1
    queued=json.loads((tmp_path/'control.json').read_text())
    assert queued['request_id']=='request1' and queued['source']=='telegram'
    supervisor.apply_reply(state,queued)
    assert state['status']=='READY' and state['feedback']['answer']=='Proceed with option A'
    assert json.loads((tmp_path/'telegram_state.json').read_text())['offset']==10

def test_first_reply_wins(tmp_path):
    path=tmp_path/'control.json'
    supervisor.queue_reply(path,{'text':'first'})
    with pytest.raises(FileExistsError):supervisor.queue_reply(path,{'text':'second'})
    assert json.loads(path.read_text())=={'text':'first'}

def test_failure_backoff_and_long_question(config,tmp_path,monkeypatch):
    state=dict(status='HUMAN',request_id='r',question='x'*3100)
    def failed(*args):raise RuntimeError('secret URL')
    monkeypatch.setattr(telegram,'api',failed)
    notifier=telegram.Telegram(config)
    notifier.tick(state,tmp_path,supervisor.write_json,supervisor.queue_reply)
    assert state['status']=='HUMAN' and notifier.next_attempt>telegram.time.time()
    monkeypatch.setattr(telegram,'api',lambda token,method,payload:
        dict(message_id=10,date=100) if method=='sendMessage' else [reply()])
    telegram.Telegram(config).tick(state,tmp_path,supervisor.write_json,supervisor.queue_reply)
    assert not (tmp_path/'control.json').exists()
    assert not json.loads((tmp_path/'telegram_state.json').read_text())['allow_reply']

def test_bounded_spawn_failure_notifies(config,tmp_path,monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules,'telegram_notify',telegram)
    calls=[]
    monkeypatch.setattr(telegram,'api',lambda token,method,payload:
        calls.append(method) or (dict(message_id=10,date=100) if method=='sendMessage' else []))
    args=Namespace(token_budget=0,window_seconds=3600,action_timeout=10,max_actions=1,
        model=None,codex_bin=str(tmp_path/'missing'),telegram=True,telegram_config=config)
    supervisor.run(args,tmp_path)
    assert calls.count('sendMessage')==1
    supervisor.run(args,tmp_path)
    assert calls.count('sendMessage')==1

def test_unthreaded_reply_gets_feedback_and_safe_audit(config,tmp_path,monkeypatch):
    update=reply();del update['message']['reply_to_message']
    sent=[]
    def api(token,method,payload):
        if method=='getUpdates':return [update]
        sent.append(payload['text']);return dict(message_id=10,date=100)
    monkeypatch.setattr(telegram,'api',api)
    state=dict(status='HUMAN',request_id='r',question='Choose A')
    telegram.Telegram(config).tick(state,tmp_path,supervisor.write_json,supervisor.queue_reply)
    assert not (tmp_path/'control.json').exists()
    assert 'not accepted' in sent[-1]
    event=json.loads((tmp_path/'telegram_events.jsonl').read_text())
    assert event['event']=='rejected_reply' and 'text' not in event

def test_transport_errors_do_not_leak_token(monkeypatch):
    import urllib.error
    def fail(*args,**kwargs):raise urllib.error.URLError('https://secret-token')
    monkeypatch.setattr(telegram.urllib.request,'urlopen',fail)
    with pytest.raises(telegram.TelegramError) as caught:
        telegram.api('secret-token','getMe',{})
    assert 'secret-token' not in str(caught.value)
