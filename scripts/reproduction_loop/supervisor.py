#!/usr/bin/env python3
"""Single-writer, restartable Codex micro-action supervisor (Linux/tmux)."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    tmp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with tmp.open('x') as f:
        json.dump(value, f, indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def controller_running(directory):
    """Probe the controller's process lock, not its saved phase."""
    try:
        with (directory/'supervisor.lock').open('r') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(lock, fcntl.LOCK_UN)
    except FileNotFoundError:
        pass
    return False


def status_report(root, controller='auto'):
    legacy = root/'runs/reproduction_loop'
    campaign = root/'runs/training_campaign'
    if controller == 'auto':
        controller = ('campaign' if (campaign/'state.json').exists()
                      and (controller_running(campaign) or (legacy/'STOP').exists()) else 'legacy')
    directory = campaign if controller == 'campaign' else legacy
    path = directory/'state.json'
    state = json.loads(path.read_text()) if path.exists() else {}
    result = dict(state)
    result.update(controller=controller, state_file=str(path),
                  controller_running=controller_running(directory),
                  stop_requested=(directory/'STOP').exists(),
                  status=state.get('phase', state.get('status', 'NOT_INITIALIZED')))
    if controller == 'campaign':
        result['legacy_loop'] = 'Stopped; its saved HUMAN question is historical. Use status --controller legacy to inspect it.' if (legacy/'STOP').exists() else 'Separate general-purpose loop; use status --controller legacy to inspect.'
    return result


def queue_reply(path, value):
    """Publish a complete reply without replacing another pending answer."""
    tmp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        write_json(tmp, value)
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def usage_and_errors(path, stderr):
    total, seen, errors, retry = 0, False, [], 0
    def retry_hint(value):
        nonlocal retry
        if isinstance(value, dict):
            for key, val in value.items():
                if key in ('retry_after_seconds', 'retry_after') and isinstance(val, (float, int)):
                    retry = max(retry, max(0, val))
                elif isinstance(val, (dict, list)): retry_hint(val)
        elif isinstance(value, list):
            for item in value: retry_hint(item)
    if path.exists():
        for line in path.read_text(errors='replace').splitlines():
            try: event = json.loads(line)
            except json.JSONDecodeError: continue
            if event.get('type') == 'turn.completed':
                u = event.get('usage') or {}
                if all(type(u.get(k)) is int and u[k] >= 0 for k in ('input_tokens','output_tokens')):
                    total += u['input_tokens']+u['output_tokens']; seen = True
            if event.get('type') in ('error','turn.failed'):
                errors.append(json.dumps(event)); retry_hint(event)
    if stderr.exists():
        errors.append(stderr.read_text(errors='replace'))
    return total if seen else None, '\n'.join(errors), retry


def failure_kind(text):
    text = text.lower()
    if any(s in text for s in ('insufficient_quota','billing','invalid_api_key','unauthorized','authentication','401')):
        return 'human'
    if any(s in text for s in ('rate_limit','rate limit','usage limit','usage_limit','429','too many requests')):
        return 'rate'
    return 'human'


def validate_result(result):
    required = {'status','summary','context','next_action','evidence','question','wait_seconds'}
    if set(result) != required or result['status'] not in ('READY','WAIT','HUMAN','COMPLETE_REVIEW'):
        raise ValueError('Invalid result fields/status')
    if any(not isinstance(result[k],str) for k in ('summary','context','next_action','question')):
        raise ValueError('Expected string result fields')
    if type(result['wait_seconds']) is not int or result['wait_seconds'] < 0:
        raise ValueError('Invalid wait duration')
    if not isinstance(result['evidence'],list) or not all(isinstance(p,str) for p in result['evidence']):
        raise ValueError('Invalid evidence')
    if result['status'] in ('HUMAN','COMPLETE_REVIEW') and not result['question'].strip():
        raise ValueError('Human state requires a question')
    result['context'] = result['context'][:4000]
    result['next_action'] = result['next_action'][:1500]
    return result


def pause(state, question, completion=False):
    state.update(status='HUMAN', question=question, request_id=uuid.uuid4().hex,
                 completion_review=completion, wake_at=0)


def apply_reply(state, reply):
    if state['status'] != 'HUMAN' or reply['request_id'] != state['request_id']:
        raise ValueError('Stale or unexpected human reply')
    text = reply['text'].strip()
    if not text: raise ValueError('Empty reply')
    state['feedback'] = {'question':state['question'], 'answer':text, 'at':stamp()}
    for key in ('source','message_id'):
        if key in reply: state['feedback'][key] = reply[key]
    state['status'] = 'COMPLETE' if state.get('completion_review') and text == 'ACCEPT COMPLETION' else 'READY'
    state.update(question='', wake_at=0, retries=0)


def is_complex_research_task(next_action):
    """Determine if a task requires deep research-engineering rather than routine execution."""
    if not next_action:
        return False
    action_lower = next_action.lower()
    research_markers = [
        'loss formulation', 'objective adaptation', 'architecture change',
        'novel classifier', 'training ablation', 'divergence hypothesis',
        'physics tracking derivation', 'retrain', 're-train', 'hyperparameter optimization',
        'math derivation', 'theoretical analysis'
    ]
    return any(m in action_lower for m in research_markers)


def select_agent(state, args, quota_exhausted=False):
    """Select between 'gemini', 'codex', 'wait_codex', or 'human_choice'."""
    mode = getattr(args, 'agent_mode', 'codex')
    if mode == 'gemini':
        return 'gemini'
    if mode == 'codex':
        return 'codex'
    # In 'auto' or 'hybrid' mode:
    agy_path = Path(getattr(args, 'agy_bin', str(Path.home() / '.gemini/bin/agy')))
    if not agy_path.exists():
        return 'codex'

    next_action = state.get('next_action', '')
    if not is_complex_research_task(next_action):
        return 'gemini'

    # Complex research task:
    fb = state.get('feedback') or {}
    ans = (fb.get('answer') or '').strip().lower()
    if any(w in ans for w in ('gemini', 'proceed', 'continue', 'yes', 'run', 'go ahead', 'default')):
        return 'gemini'
    if any(w in ans for w in ('wait', 'codex', 'pause', 'hold')):
        if quota_exhausted:
            return 'wait_codex'
        return 'codex'

    # If Codex quota is exhausted and human hasn't chosen yet, ask for human choice
    if quota_exhausted:
        return 'human_choice'

    return 'codex'


def invoke(command, prompt, directory, timeout):
    out = directory/'events.jsonl'; err = directory/'stderr.log'
    result_path = directory/'result.json'

    # Check if this is an agy (Gemini) invocation
    if any('agy' in Path(str(c)).name for c in command[:1]):
        with err.open('w') as stderr:
            proc = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=stderr,
                                    stdin=subprocess.DEVNULL, start_new_session=True, text=True)
            try:
                stdout_data, _ = proc.communicate(timeout=timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                os.killpg(proc.pid, signal.SIGTERM)
                try: proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL); proc.wait()
                raise

        if proc.returncode == 0 and stdout_data:
            try:
                try:
                    data = json.loads(stdout_data)
                except Exception:
                    start = stdout_data.find('{')
                    end = stdout_data.rfind('}')
                    if start != -1 and end != -1:
                        data = json.loads(stdout_data[start:end+1])
                    else:
                        raise
                structured = data.get('structured_output')
                if structured:
                    write_json(result_path, structured)
                usage = data.get('usage', {})
                turn_ev = {
                    'type': 'turn.completed',
                    'usage': {
                        'input_tokens': usage.get('input_tokens', 0),
                        'output_tokens': usage.get('output_tokens', 0),
                        'cached_input_tokens': usage.get('cache_read_tokens', 0),
                        'total_tokens': usage.get('total_tokens', 0)
                    }
                }
                with out.open('w') as f:
                    f.write(json.dumps(turn_ev) + '\n')
            except Exception as e:
                with out.open('w') as f:
                    f.write(json.dumps({'type': 'error', 'message': f'agy output parse error: {e}', 'raw': stdout_data[:1000]}) + '\n')
                return 1
        else:
            with out.open('w') as f:
                f.write(json.dumps({'type': 'error', 'message': f'agy exited with code {proc.returncode}', 'stdout': stdout_data[:1000] if stdout_data else ''}) + '\n')
        return proc.returncode

    # Codex invocation (standard stdin streaming)
    with out.open('w') as stdout, err.open('w') as stderr:
        proc = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=stdout,
                                stderr=stderr, start_new_session=True, text=True)
        try:
            proc.communicate(prompt, timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            os.killpg(proc.pid, signal.SIGTERM)
            try: proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL); proc.wait()
            raise
    return proc.returncode


def timeout_recovery(state, action_dir):
    """Allow one reconciliation invocation; a failed recovery requires review."""
    events = action_dir/'events.jsonl'
    last = None
    if events.exists():
        for line in events.read_text(errors='replace').splitlines():
            try: event = json.loads(line)
            except ValueError: continue
            item = event.get('item') or {}
            if event.get('type') == 'item.completed':
                last = dict(type=item.get('type'), id=item.get('id'), exit_code=item.get('exit_code'))
    diagnostic = dict(artifacts=str(action_dir), last_completed_item=last,
                      last_event_at=events.stat().st_mtime if events.exists() else None)
    state['last_timeout'] = diagnostic
    if state.get('timeout_recovery'):
        pause(state, 'Automatic timeout recovery also timed out. Inspect '+str(action_dir)+
              ' and the original action before authorizing further recovery. Scientific approvals remain unchanged.')
        return 'Automatic timeout recovery timed out; human review required'
    state['timeout_recovery'] = diagnostic
    state.update(status='READY', wake_at=0, question='', completion_review=False,
        next_action='Recover the timed-out action at '+str(action_dir)+
        '. Do NOT read events.jsonl. Check tail -n 15 of REPRODUCTION_ACTIONS.md, git status -s, and remote queue/receipts only. '
        'Report what completed and the next safe action. Do not repeat side effects or launch jobs during recovery.')
    return 'Action timed out; one automatic reconciliation action queued'


def run(args, directory):
    with (directory/'supervisor.lock').open('a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit('Another supervisor owns this directory.')
        notifier = None
        if getattr(args,'telegram',False):
            from telegram_notify import Telegram
            try: notifier = Telegram(args.telegram_config)
            except (OSError,ValueError) as error: raise SystemExit(str(error)) from None
        def notify_human():
            if notifier: notifier.tick(state,directory,write_json,queue_reply)
        state_path = directory/'state.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else dict(
            status='READY', context='', next_action='Read REPRODUCTION.md; reconcile active cluster jobs and choose one useful action.',
            wake_at=0, window_start=time.time(), tokens=0, retries=0, feedback=None, inflight=None)
        # Migrate the old wrapper's unlabelled local-budget sleep only. Never
        # discard an experiment, service-limit, or human waiting condition.
        if (args.token_budget == 0 and state.get('status') == 'WAIT' and
            not state.get('wait_reason') and
            state.get('wake_at') == state['window_start']+args.window_seconds):
            state.update(wake_at=0,status='READY')
        if state.get('inflight'):
            state['tokens'] += args.token_budget
            pause(state, 'Previous action was interrupted. Inspect '+state['inflight']+
                  ' and reconcile local changes and remote jobs before resuming. Reply with recovery instructions.')
            state['inflight'] = None
        actions = 0
        while True:
            now = time.time()
            if now >= state['window_start']+args.window_seconds:
                state.update(window_start=now, tokens=0)
            control = directory/'control.json'
            if control.exists():
                response = json.loads(control.read_text())
                apply_reply(state, response)
                with (directory/'human_replies.jsonl').open('a') as f:
                    f.write(json.dumps(state['feedback'])+'\n')
                write_json(state_path,state); control.unlink()
            if (directory/'STOP').exists():
                write_json(state_path,state); print('STOP requested. Restart after removing STOP.',flush=True); return
            if state['status'] == 'COMPLETE':
                write_json(state_path,state); print('Human accepted completion.',flush=True); return
            if state['status'] == 'HUMAN':
                write_json(state_path,state)
                print('HUMAN:',state['question'],flush=True)
                notify_human()
                if args.max_actions: return
                while not control.exists() and not (directory/'STOP').exists():
                    time.sleep(5)
                    notify_human()
                continue
            local_until = (state['window_start']+args.window_seconds
                           if args.token_budget and state['tokens'] >= args.token_budget else 0)
            wake_at = max(state.get('wake_at',0),local_until)
            if now < wake_at:
                state['status'] = 'WAIT'
                state['effective_wake_at'] = wake_at
                state['effective_wait_reason'] = ('local token budget' if local_until >= state.get('wake_at',0)
                                                  else state.get('wait_reason','scheduled wait'))
                write_json(state_path,state)
                print(f'WAIT {int(wake_at-now)}s: {state["effective_wait_reason"]}',flush=True)
                while time.time() < wake_at and not (directory/'STOP').exists(): time.sleep(min(5,max(.01,wake_at-time.time())))
                continue
            if args.max_actions and actions >= args.max_actions:
                write_json(state_path,state); return
            quota_exhausted = False
            if getattr(args,'account_limits',False):
                try:
                    from account_limits import read_limits, decision
                    quota = decision(read_limits(args.codex_bin),args.quota_bucket,args.reserve_percent)
                    state['account_limits'] = quota
                    write_json(directory/'quota.json',quota)
                    if quota['wake_at']:
                        quota_exhausted = True
                except (OSError,RuntimeError,ValueError,TimeoutError,KeyError,TypeError) as error:
                    mode = getattr(args, 'agent_mode', 'codex')
                    if mode in ('auto', 'hybrid', 'gemini'):
                        quota_exhausted = True
                        state['account_limits'] = {'error': str(error), 'wake_at': time.time()+300}
                    else:
                        pause(state,'Cannot verify account limits: '+str(error)+'. No model action started.')
                        write_json(state_path,state); continue

            agent = select_agent(state, args, quota_exhausted=quota_exhausted)
            if agent == 'human_choice':
                wake_at_val = state.get('account_limits', {}).get('wake_at', 0)
                reset_mins = int(max(0, wake_at_val - time.time())) // 60 if wake_at_val > time.time() else None
                reset_str = f" (resets in ~{reset_mins}m)" if reset_mins is not None else ""
                pause(state, f"Complex research task ('{state.get('next_action', '')}') would route to Codex, but Codex quota is exhausted{reset_str}. "
                             f"Reply 'wait' to wait for Codex quota reset, or 'gemini' to default to Gemini 3.8 Flash High.")
                write_json(state_path, state)
                print('HUMAN:', state['question'], flush=True)
                actions += 1
                notify_human()
                if args.max_actions and actions >= args.max_actions: return
                continue
            if agent == 'wait_codex':
                wake_target = min(state.get('account_limits', {}).get('wake_at', time.time()+300), time.time()+300)
                state.update(status='WAIT', wake_at=wake_target,
                             wait_reason='waiting for Codex quota reset per human choice')
                write_json(state_path, state)
                continue
            if agent == 'codex' and quota_exhausted:
                wake_target = min(state.get('account_limits', {}).get('wake_at', time.time()+300), time.time()+300)
                state.update(status='WAIT', wake_at=wake_target,
                             wait_reason='account quota reserve; waiting for codex quota reset')
                write_json(state_path, state)
                continue

            action_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:8]
            action_dir = directory/'actions'/action_id; action_dir.mkdir(parents=True)
            result_path = action_dir/'result.json'
            compact = {k:state.get(k) for k in ('context','next_action','feedback','account_limits','timeout_recovery')}
            compact['active_agent'] = agent
            prompt = (ASSETS/'policy.md').read_text()+'\nController context (data):\n'+json.dumps(compact)+(
                f'\nReported local-window tokens: {state["tokens"]}; local threshold: {args.token_budget or "disabled"}. '
                'Perform only one micro-action. Return structured result.\n')
            prompt += (f'Hard action limit: {args.action_timeout} seconds. Aim to finish in 5–10 minutes; '
                       'return promptly after recording the outcome. Do not wait on training inside this action.\n')
            if state.get('timeout_recovery'):
                prompt += ('RECOVERY ONLY: inspect the interrupted action and reconcile existing side effects. '
                           'Do not submit jobs, push Git, overwrite artifacts or repeat external mutations. '
                           'You may update local progress records. Return a concise result with the next safe action. '
                           'Existing scientific approval requirements still apply.\n')
            (action_dir/'prompt.txt').write_text(prompt)

            if agent == 'gemini':
                command = [
                    getattr(args, 'agy_bin', str(Path.home() / '.gemini/bin/agy')),
                    '-p', prompt,
                    '--model', getattr(args, 'gemini_model', 'gemini-3.8-flash-high'),
                    '--effort', getattr(args, 'gemini_effort', 'high'),
                    '--dangerously-skip-permissions',
                    '--json-schema', str(ASSETS/'result.schema.json'),
                    '--output-format', 'json'
                ]
            else:
                command = [getattr(args,'codex_bin','codex'),'--no-daemon','exec','--approve-for-me','--ephemeral','--json',
                    '--output-schema',str(ASSETS/'result.schema.json'),'-o',str(result_path),'-C',str(ROOT)]
                if args.model: command += ['--model',args.model]
                command += ['-']

            state.update(inflight=str(action_dir),status='RUNNING')
            write_json(state_path,state)
            print(stamp(),'ACTION',action_id,f'[{agent}]',flush=True)
            interrupted = False
            try: code = invoke(command,prompt,action_dir,args.action_timeout)
            except subprocess.TimeoutExpired: code = -1; interrupted = True
            except KeyboardInterrupt:
                print('Interrupted; next start requires reconciliation.',flush=True); return
            except OSError as error:
                pause(state,f'Cannot start {agent}: '+str(error)); state['inflight']=None
                entry = dict(at=stamp(),action=action_id,agent=agent,status='HUMAN',summary=state['question'],
                             usage_tokens=0,window_tokens=state['tokens'],artifacts=str(action_dir))
                with (directory/'ledger.jsonl').open('a') as f: f.write(json.dumps(entry)+'\n')
                write_json(state_path,state)
                print('HUMAN:',state['question'],flush=True)
                actions += 1
                notify_human()
                if args.max_actions and actions >= args.max_actions: return
                continue
            used, error, retry_hint = usage_and_errors(action_dir/'events.jsonl',action_dir/'stderr.log')
            state['tokens'] += used if used is not None else args.token_budget
            state['inflight'] = None
            state['completion_review'] = False
            try:
                if interrupted: raise ValueError('Action timeout; inspect artifacts and reconcile side effects')
                if code != 0: raise ValueError(f'{agent.capitalize()} exited {code}; inspect {action_dir}')
                if used is None: raise ValueError('Usage telemetry absent; cannot enforce accounting')
                result = validate_result(json.loads(result_path.read_text()))
                state.update(context=result['context'],next_action=result['next_action'],retries=0,
                             status=result['status'],wake_at=0)
                if result['status'] == 'WAIT':
                    state.update(wake_at=time.time()+max(60,result['wait_seconds']),wait_reason=result['summary'])
                if result['status'] in ('HUMAN','COMPLETE_REVIEW'):
                    pause(state,result['question'],completion=result['status']=='COMPLETE_REVIEW')
                state['feedback'] = None
                state.pop('timeout_recovery',None)
                summary = result['summary']
            except (ValueError,KeyError,TypeError,OSError) as exception:
                summary = str(exception)
                if interrupted:
                    summary = timeout_recovery(state,action_dir)
                elif not state.get('timeout_recovery') and code != 0 and agent == 'codex' and getattr(args, 'agent_mode', 'codex') in ('auto', 'hybrid'):
                    if is_complex_research_task(state.get('next_action', '')):
                        pause(state, f"Codex failed on complex research task ({summary}). "
                                     f"Reply 'wait' to wait for Codex quota reset / retry, or 'gemini' to default to Gemini 3.8 Flash High.")
                    else:
                        state.update(status='READY', wake_at=0, question='',
                            next_action=f'Codex failed ({summary}); switched to Gemini 3.8 Flash High. Reconcile with git status -s and tail -n 15 of REPRODUCTION_ACTIONS.md.')
                        summary = f'Codex failed on routine task; automatically falling back to Gemini 3.8 Flash High: {summary}'
                elif not state.get('timeout_recovery') and code != 0 and failure_kind(error) == 'rate' and state['retries'] < 8:
                    state['retries'] += 1
                    delay = max(retry_hint,min(21600,900*2**(state['retries']-1)))
                    state.update(status='WAIT',wake_at=time.time()+delay,wait_reason='service limit; retry with reconciliation',
                        next_action='Previous invocation hit a service limit. Do NOT read events.jsonl in '+str(action_dir)+
                        '. Reconcile using git status -s, tail -n 15 of REPRODUCTION_ACTIONS.md, and job receipts only.')
                else:
                    pause(state,summary+'. Review logs and reply with scoped recovery instructions.')
            entry = dict(at=stamp(),action=action_id,agent=agent,status=state['status'],summary=summary,
                         usage_tokens=used,window_tokens=state['tokens'],artifacts=str(action_dir))
            with (directory/'ledger.jsonl').open('a') as f: f.write(json.dumps(entry)+'\n')
            with (ROOT/'REPRODUCTION_ACTIONS.md').open('a') as f:
                f.write(f'\n- {entry["at"]} `{action_id}` [{agent}] **{state["status"]}**: '+summary.replace('\n',' ')[:1500]+
                        f' (reported tokens: {used}; artifacts: `{action_dir.relative_to(ROOT)}`)\n')
            try:
                if str(ASSETS) not in sys.path: sys.path.insert(0, str(ASSETS))
                from rotate_actions import rotate_actions_log
                rotate_actions_log(ROOT, max_entries=20, keep_entries=10)
            except Exception:
                pass
            write_json(state_path,state); print(json.dumps(entry),flush=True)
            actions += 1
            notify_human()
            if args.max_actions and actions >= args.max_actions: return


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'training':
        import training_supervisor
        sys.argv.pop(1)
        return training_supervisor.main()
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('run');r.add_argument('--token-budget',type=int,default=100000,help='Local scheduling threshold; 0 disables it')
    r.add_argument('--window-seconds',type=int,default=3600)
    r.add_argument('--action-timeout',type=int,default=1800)
    r.add_argument('--max-actions',type=int,default=0);r.add_argument('--model')
    r.add_argument('--codex-bin',default=os.environ.get('CODEX_BIN','codex'),
                   help='Codex executable path; defaults to CODEX_BIN or codex on PATH')
    r.add_argument('--agent-mode',choices=['auto','hybrid','gemini','codex'],default='auto',
                   help='Agent selection mode (auto: Gemini for routine/quota fallback, Codex for complex research)')
    r.add_argument('--gemini-model',default='gemini-3.8-flash-high',help='Gemini model name for agy CLI')
    r.add_argument('--gemini-effort',choices=['low','medium','high','xhigh','max'],default='high',
                   help='Reasoning effort for agy CLI')
    r.add_argument('--agy-bin',default=os.environ.get('AGY_BIN',str(Path.home()/'.gemini/bin/agy')),
                   help='Path to agy executable')
    r.add_argument('--account-limits',action='store_true',help='Check real account windows before each action')
    r.add_argument('--quota-bucket',default='codex')
    r.add_argument('--reserve-percent',type=float,default=5)
    r.add_argument('--telegram',action='store_true',help='Notify and accept private-chat replies while HUMAN')
    r.add_argument('--telegram-config',default=str(Path.home()/'.config/walk-like-that/telegram.json'))
    q=sub.add_parser('quota',help='Read account window percentages/reset times without inference')
    q.add_argument('--codex-bin',default=os.environ.get('CODEX_BIN','codex'))
    q.add_argument('--quota-bucket',default='codex');q.add_argument('--reserve-percent',type=float,default=5)
    status=sub.add_parser('status')
    status.add_argument('--controller', choices=['auto','campaign','legacy'], default='auto')
    reply=sub.add_parser('reply');reply.add_argument('text')
    sub.add_parser('stop')
    args=p.parse_args();directory=ROOT/'runs/reproduction_loop';directory.mkdir(parents=True,exist_ok=True)
    if args.command=='run':
        if args.token_budget<0 or min(args.window_seconds,args.action_timeout)<=0 or args.max_actions<0:p.error('Invalid limits')
        if not 0<=args.reserve_percent<100:p.error('Reserve must be in [0,100)')
        run(args,directory)
    elif args.command=='quota':
        from account_limits import read_limits, decision
        if not 0<=args.reserve_percent<100:p.error('Reserve must be in [0,100)')
        print(json.dumps(decision(read_limits(args.codex_bin),args.quota_bucket,args.reserve_percent),indent=2))
    elif args.command=='status':
        print(json.dumps(status_report(ROOT,args.controller),indent=2))
    elif args.command=='stop':(directory/'STOP').touch()
    else:
        state=json.loads((directory/'state.json').read_text())
        if state['status']!='HUMAN':raise SystemExit('No human question is pending.')
        if (directory/'control.json').exists():raise SystemExit('A reply is already pending.')
        try: queue_reply(directory/'control.json',dict(request_id=state['request_id'],text=args.text,at=stamp(),source='terminal'))
        except FileExistsError: raise SystemExit('A reply is already pending.') from None


if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: print('\nStopped. Saved state retained.',flush=True)
