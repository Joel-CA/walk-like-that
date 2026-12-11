"""Read quota metadata through Codex app-server; no inference or credit redemption."""
import json
import math
import os
import selectors
import signal
import subprocess
import time


def read_limits(codex_bin='codex', timeout=30):
    proc = subprocess.Popen([codex_bin,'--no-daemon','app-server','--listen','stdio://'],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,start_new_session=True)
    selector=selectors.DefaultSelector();selector.register(proc.stdout,selectors.EVENT_READ)
    pending=b'';deadline=time.monotonic()+timeout
    def send(obj):
        proc.stdin.write((json.dumps(obj)+'\n').encode());proc.stdin.flush()
    def receive(request_id):
        nonlocal pending
        while time.monotonic()<deadline:
            while b'\n' in pending:
                line,pending=pending.split(b'\n',1)
                try: obj=json.loads(line)
                except ValueError:continue
                if obj.get('id')==request_id:
                    if 'error' in obj:raise RuntimeError('Account limits request failed: '+str(obj['error'].get('message','unknown error')))
                    return obj['result']
            if not selector.select(max(0,deadline-time.monotonic())):break
            chunk=os.read(proc.stdout.fileno(),65536)
            if not chunk:raise RuntimeError('Codex app-server closed before returning account limits')
            pending+=chunk
        raise TimeoutError('Timed out reading account limits')
    try:
        send(dict(id=1,method='initialize',params=dict(clientInfo=dict(name='wlt_quota_reader',version='1.0'))))
        receive(1);send(dict(method='initialized'))
        send(dict(id=2,method='account/rateLimits/read'))
        raw=receive(2)
        # Keep quota fields only; never persist auth/account objects or credits.
        buckets=raw.get('rateLimitsByLimitId') or {}
        legacy=raw.get('rateLimits')
        if legacy and not buckets:buckets={legacy.get('limitId') or 'codex':legacy}
        return {key:{'windows':[dict(used_percent=w.get('usedPercent'),
                    duration_minutes=w.get('windowDurationMins'),resets_at=w.get('resetsAt'))
                    for w in (value.get('primary'),value.get('secondary')) if w is not None],
                    'limit_reached_type':value.get('rateLimitReachedType')}
                for key,value in buckets.items()}
    finally:
        selector.close()
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(timeout=3)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        proc.stdin.close();proc.stdout.close()


def decision(buckets,bucket='codex',reserve_percent=5,now=None):
    now=time.time() if now is None else now
    if bucket not in buckets:raise ValueError(f'Quota bucket {bucket!r} unavailable; available: {list(buckets)}')
    selected=buckets[bucket];windows=selected['windows']
    if not windows:raise ValueError('Account quota windows unavailable (API-key accounts may not expose them)')
    blocked=[];display=[]
    for w in windows:
        used,duration,reset=(w.get(k) for k in ('used_percent','duration_minutes','resets_at'))
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in (used,duration,reset)):
            raise ValueError('Incomplete account quota window metadata')
        if used<0 or duration<=0 or reset<=0:raise ValueError('Invalid account quota window metadata')
        remaining=max(0,100-used)
        display.append(dict(remaining_percent=remaining,duration_minutes=duration,resets_at=reset))
        if remaining<=reserve_percent:blocked.append(reset+30 if reset>now else now+300)
    if selected.get('limit_reached_type') and not blocked:
        raise ValueError('Service reports a reached limit not explained by quota windows; inspect account status')
    return dict(bucket=bucket,checked_at=now,windows=display,
                wake_at=max(blocked) if blocked else 0,reserve_percent=reserve_percent)
