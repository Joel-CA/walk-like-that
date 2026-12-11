import importlib.util
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/reproduction_loop'))
import action_notifier as n


def save(path,state):path.write_text(json.dumps(state))


def test_campaign_start_skips_history_then_queues_monitor_once(tmp_path):
    p=tmp_path/'state.json';cursor={}
    state={'phase':'MONITOR','job_id':'123','last_monitor':{'summary':'epoch11','alert':False}}
    save(p,state);n.collect(p,'campaign',cursor)
    assert cursor['pending']==[]
    state['last_monitor']['summary']='epoch12';save(p,state)
    n.collect(p,'campaign',cursor);n.collect(p,'campaign',cursor)
    assert len(cursor['pending'])==1 and cursor['pending'][0]['agent']=='gemini'
    restored=json.loads(json.dumps(cursor));n.collect(p,'campaign',restored)
    assert len(restored['pending'])==1


def test_campaign_review_submission_and_hold_have_distinct_events():
    state={'phase':'HUMAN','job_id':'123','reason':'metric regression',
           'last_review':{'path':'review.json','result':{'reviewed_job':'123','epoch':20,'decision':'hold','reasoning':'regression'}},
           'last_submission':{'job_id':'123','start_epoch':11,'stop_epoch':20,'walltime_seconds':86400}}
    events=n.campaign_events(state)
    assert {e['status'] for e in events}=={'REVIEW','SUBMITTED','HUMAN'}
    assert 'Telegram replies cannot resume' in events[-1]['summary']


def test_failed_delivery_is_retained_across_restart_and_source_change(tmp_path):
    cursor={'pending':[{'summary':'test','id':'id','usage_tokens':None}]};saves=[]
    assert not n.deliver(cursor,{'token':'unused','chat_id':1},lambda:saves.append(1),sender=lambda *a:False)
    restored=json.loads(json.dumps(cursor));assert len(restored['pending'])==1 and not saves
    assert n.deliver(restored,{'token':'unused','chat_id':1},lambda:saves.append(1),sender=lambda *a:True)
    assert restored['pending']==[] and saves==[1]


def test_html_and_missing_usage_are_safe():
    text=n.format_entry({'status':'HUMAN','summary':'loss < 1 & <b>injected</b>','usage_tokens':None})
    assert '&lt;b&gt;injected&lt;/b&gt;' in text and 'not reported' in text
    assert len(n.format_entry({'summary':'<'*10000}))<4096


def test_legacy_partial_lines_and_rotation(tmp_path):
    p=tmp_path/'ledger';p.write_text('{"summary":"old"}\n');cursor={}
    n.collect(p,'legacy',cursor);assert cursor['pending']==[]
    with p.open('a') as f:f.write('{"summary":"new"}')
    n.collect(p,'legacy',cursor);assert cursor['pending']==[]
    with p.open('a') as f:f.write('\n')
    n.collect(p,'legacy',cursor);assert len(cursor['pending'])==1
    p.unlink();p.write_text('{"summary":"rotated"}\n')
    n.collect(p,'legacy',cursor);assert len(cursor['pending'])==2
