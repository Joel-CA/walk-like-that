#!/usr/bin/env python3
"""Token-free Telegram notifications for the training campaign or legacy ledger.

This is a one-way notifier. It never approves reviews, submits jobs or reads replies.
Durable pending messages survive restarts; an ambiguous send can be delivered twice.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
from html import escape
import json
import os
from pathlib import Path
import stat
import time
import urllib.error
import urllib.request

from supervisor import write_json

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT/'runs/reproduction_loop/ledger.jsonl'
CAMPAIGN = ROOT/'runs/training_campaign/state.json'
DEFAULT_CONFIG = Path.home()/'.config/walk-like-that/telegram.json'
POLL_INTERVAL = 5
RETRY_DELAY = 60


def load_config(path=DEFAULT_CONFIG):
    path = Path(path).expanduser()
    info = path.stat()
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise ValueError('Telegram config must be owned by you with mode 600')
    cfg = json.loads(path.read_text())
    if not isinstance(cfg.get('token'), str) or not cfg['token']:
        raise ValueError('Missing bot token in Telegram config')
    if type(cfg.get('chat_id')) is not int or cfg['chat_id'] <= 0:
        raise ValueError('Missing or invalid private chat_id')
    return cfg


def send_telegram(token, chat_id, text):
    payload = json.dumps({'chat_id':chat_id, 'text':text, 'parse_mode':'HTML',
                          'disable_web_page_preview':True}).encode()
    request = urllib.request.Request(f'https://api.telegram.org/bot{token}/sendMessage',
        data=payload, headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return bool(json.load(response).get('ok'))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
        print('[notifier] Telegram send failed: '+type(error).__name__,flush=True)
        return False


def format_entry(entry):
    # Truncate before HTML escaping so entities/tags cannot be cut in half.
    status = escape(str(entry.get('status','?'))[:40])
    agent = escape(str(entry.get('agent','controller'))[:40])
    summary = escape(str(entry.get('summary','(no summary)'))[:400])
    action = escape(str(entry.get('action',''))[:60])
    tokens = entry.get('usage_tokens')
    usage = f'{tokens:,}' if type(tokens) is int else 'not reported'
    ts = escape(str(entry.get('at',''))[:32])
    return f'<b>{status}</b> [{agent}] {ts}\n\n{summary}\n\n<i>tokens: {usage} · {action}</i>'


def event(kind, value, status, agent, summary):
    identity = hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
    return dict(id=kind+':'+identity, status=status, agent=agent, summary=summary,
                action='campaign/'+kind, at=datetime.now(timezone.utc).isoformat())


def campaign_events(state):
    events = []
    job = state.get('job_id','?')
    if state.get('last_monitor'):
        monitor = state['last_monitor']
        events.append(event('monitor',monitor,'MONITOR',state.get('last_monitor_agent','gemini'),monitor.get('summary','')))
    if state.get('last_review'):
        review=state['last_review'];result=review['result']
        events.append(event('review',review,'REVIEW','codex',
            f"Job {result['reviewed_job']}, epoch {result['epoch']}: {result['decision']}. "+result['reasoning']))
    if state.get('last_submission'):
        receipt=state['last_submission']
        events.append(event('submission',receipt,'SUBMITTED','controller',
            f"Continuation job {receipt.get('job_id',job)} submitted: epochs "
            f"{receipt.get('start_epoch','?')}–{receipt.get('stop_epoch','?')}; "
            f"wall time {receipt.get('walltime_seconds',0)/3600:g} hours. Codex review approved."))
    phase=state.get('phase')
    if phase in ('REVIEW','SUBMIT','HUMAN','FINISHED'):
        detail=state.get('reason','') if phase=='HUMAN' else ''
        if phase=='REVIEW':detail=state.get('wait_reason') or 'Awaiting mandatory Codex review; no continuation authorized yet.'
        if phase=='SUBMIT':detail='Codex approved; controller is preparing/reconciling a durable submission request.'
        if phase=='FINISHED':detail='Epoch 100 completed and passed final Codex review. Broader paper/physics reproduction is not implied.'
        if phase=='HUMAN':detail+=' Notifications only: reply in the assistant chat for recovery; Telegram replies cannot resume training.'
        events.append(event('phase',dict(job=job,phase=phase,detail=detail),phase,'controller',f'Job {job}: '+detail))
    if state.get('last_error'):
        events.append(event('error',dict(job=job,error=state['last_error']),'ERROR','controller',
                            f'Job {job}: '+state['last_error']))
    return events


def read_legacy(path, cursor, replay=0):
    info=path.stat(); inode=[info.st_dev,info.st_ino]
    if 'offset' not in cursor:
        cursor.update(offset=info.st_size,inode=inode)
        if not replay:return []
        with path.open() as f:lines=f.readlines()[-replay:]
    else:
        if cursor.get('inode')!=inode or info.st_size<cursor['offset']:
            cursor.update(offset=0,inode=inode)
        lines=[]
        with path.open('rb') as f:
            f.seek(cursor['offset'])
            while True:
                line=f.readline()
                if not line or not line.endswith(b'\n'):break
                lines.append(line.decode(errors='replace'));cursor['offset']=f.tell()
    entries=[]
    for line in lines:
        try:
            e=json.loads(line)
            e['id']='legacy:'+hashlib.sha256(line.strip().encode()).hexdigest()
            entries.append(e)
        except (ValueError,TypeError):continue
    return entries


def collect(path, source, cursor, replay=0):
    if not path.exists():return
    new_source='initialized' not in cursor
    if source=='campaign':
        events=campaign_events(json.loads(path.read_text()))
    else:
        events=read_legacy(path,cursor,replay if new_source else 0)
    known=set(cursor.get('known',[]));pending=cursor.setdefault('pending',[])
    for e in events:
        if e['id'] in known:continue
        known.add(e['id'])
        # Default startup skips historical campaign state. Later events are durable.
        if not (new_source and source=='campaign' and not replay):pending.append(e)
    cursor.update(known=sorted(known),initialized=True)


def deliver(cursor, config, save, sender=send_telegram):
    while cursor.get('pending'):
        entry=cursor['pending'][0]
        if not sender(config['token'],config['chat_id'],format_entry(entry)):
            return False
        cursor['pending'].pop(0);save()
    return True


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=str(DEFAULT_CONFIG))
    parser.add_argument('--source',choices=['auto','campaign','legacy'],default='auto')
    parser.add_argument('--ledger',help='Explicit legacy ledger (selects legacy in auto mode)')
    parser.add_argument('--campaign-state',default=str(CAMPAIGN))
    parser.add_argument('--cursor',default=str(ROOT/'runs/action_notifier/cursor.json'))
    parser.add_argument('--replay',type=int,default=0,help='Replay recent legacy entries, or current campaign events, on first use')
    args=parser.parse_args()
    if args.replay<0:parser.error('replay must be nonnegative')
    config=load_config(args.config)
    cursor_path=Path(args.cursor);cursor_path.parent.mkdir(parents=True,exist_ok=True)
    with cursor_path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        book=json.loads(cursor_path.read_text()) if cursor_path.exists() else {'sources':{}}
        retry_at=0;last_source=None
        def save():write_json(cursor_path,book)
        while True:
            source=args.source
            if source=='auto':source='legacy' if args.ledger else ('campaign' if Path(args.campaign_state).exists() else 'legacy')
            path=Path(args.campaign_state) if source=='campaign' else Path(args.ledger or LEDGER)
            key=source+':'+str(path.resolve())
            cursor=book['sources'].setdefault(key,{})
            if key!=last_source:print('[notifier] Watching '+key,flush=True);last_source=key
            try:
                collect(path,source,cursor,args.replay);save()
                if time.time()>=retry_at:
                    # Keep pending messages even if auto mode switched its source.
                    for stored in book['sources'].values():
                        if not deliver(stored,config,save):retry_at=time.time()+RETRY_DELAY;break
            except (OSError,ValueError,KeyError,TypeError) as error:
                print('[notifier] Read/cursor failure: '+type(error).__name__,flush=True)
            time.sleep(POLL_INTERVAL)


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:print('\n[notifier] Stopped.',flush=True)
