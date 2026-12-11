"""Opt-in private-chat HUMAN notifications and request-bound replies."""
import argparse
import getpass
import json
import os
from pathlib import Path
import secrets
import stat
import time
import urllib.error
import urllib.request

DEFAULT_CONFIG = Path.home()/'.config/walk-like-that/telegram.json'


class TelegramError(RuntimeError):
    """Safe to log: never contains a request URL or token."""


def api(token, method, payload):
    request = urllib.request.Request('https://api.telegram.org/bot'+token+'/'+method,
        data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(request,timeout=15) as response: result=json.load(response)
    except urllib.error.HTTPError as error:
        raise TelegramError(f'Telegram HTTP {error.code}') from None
    except (urllib.error.URLError,TimeoutError,OSError,ValueError) as error:
        reason = getattr(error,'reason',error)
        raise TelegramError('Telegram connection/response failure: '+type(reason).__name__) from None
    if not result.get('ok'):raise TelegramError('Telegram rejected the request')
    return result['result']


def load_config(path):
    path=Path(path).expanduser();info=path.stat()
    if info.st_uid!=os.getuid() or stat.S_IMODE(info.st_mode)&0o077:
        raise ValueError('Telegram config must be owned by you with mode 600')
    value=json.loads(path.read_text())
    if (not isinstance(value.get('token'),str) or not value['token'] or
        type(value.get('chat_id')) is not int or type(value.get('user_id')) is not int or
        value['chat_id']<=0 or value['user_id']!=value['chat_id']):
        raise ValueError('Invalid private-chat Telegram configuration')
    return value


def accepted_reply(update, config, receipt):
    message=update.get('message',{})
    sender=message.get('from',{});chat=message.get('chat',{})
    if (chat.get('type')!='private' or chat.get('id')!=config['chat_id'] or
        sender.get('id')!=config['user_id'] or sender.get('is_bot',False) or
        message.get('reply_to_message',{}).get('message_id')!=receipt.get('message_id') or
        not receipt.get('allow_reply') or message.get('date',0)<receipt.get('sent_at',0) or
        'forward_origin' in message):return None
    text=message.get('text','').strip()
    return text if text and len(text)<=6000 else None


class Telegram:
    def __init__(self,config_path):
        self.config=load_config(config_path)
        self.next_attempt=0

    def tick(self,state,directory,save,queue):
        """Called only while HUMAN. Failure preserves the terminal reply path."""
        if state['status']!='HUMAN' or time.time()<self.next_attempt:return
        path=directory/'telegram_state.json'
        try:
            receipt=json.loads(path.read_text()) if path.exists() else {}
            if receipt.get('request_id')!=state['request_id'] or receipt.get('chat_id')!=self.config['chat_id']:
                question=state['question'];allow=len(question)<=3000
                text='Walk Like This needs your review\nRequest: '+state['request_id']+'\n\n'
                text+=question if allow else question[:3000]+'\n[Truncated: inspect the full question and reply in the terminal.]'
                if allow:text+='\n\nUse Telegram Reply on THIS message to answer. Your text becomes scoped feedback, not a shell command.'
                sent=api(self.config['token'],'sendMessage',dict(chat_id=self.config['chat_id'],text=text))
                receipt=dict(request_id=state['request_id'],chat_id=self.config['chat_id'],message_id=sent['message_id'],
                    sent_at=sent['date'],allow_reply=allow,offset=receipt.get('offset',0))
                save(path,receipt)
            if (directory/'control.json').exists():return
            updates=api(self.config['token'],'getUpdates',dict(offset=receipt.get('offset',0),timeout=0,
                                                               allowed_updates=['message']))
            for update in updates:
                text=accepted_reply(update,self.config,receipt)
                if text:
                    # Queue durably before acknowledging the update offset.
                    try:queue(directory/'control.json',dict(request_id=state['request_id'],text=text,
                        at=time.time(),source='telegram',message_id=update['message']['message_id']))
                    except FileExistsError:pass
                    receipt['offset']=update['update_id']+1;save(path,receipt)
                    break
                receipt['offset']=update['update_id']+1;save(path,receipt)
                message=update.get('message',{})
                paired=(message.get('chat',{}).get('type')=='private' and
                        message.get('chat',{}).get('id')==self.config['chat_id'] and
                        message.get('from',{}).get('id')==self.config['user_id'])
                if paired:
                    reason=('reply must target the current review notification'
                            if message.get('reply_to_message',{}).get('message_id')!=receipt['message_id']
                            else 'reply failed text, date, forwarding, or review-length checks')
                    with (directory/'telegram_events.jsonl').open('a') as log:
                        log.write(json.dumps(dict(at=time.time(),event='rejected_reply',
                            request_id=state['request_id'],message_id=message.get('message_id'),reason=reason))+'\n')
                    api(self.config['token'],'sendMessage',dict(chat_id=self.config['chat_id'],
                        text='Your message was not accepted: '+reason+'. Use Reply on the original review question, or answer with the supervisor reply command in your terminal.'))
            self.next_attempt=time.time()+5
        except (RuntimeError,OSError,ValueError,KeyError,TypeError) as error:
            # Do not expose exception URLs: Telegram URLs contain the bot token.
            detail=str(error) if isinstance(error,TelegramError) else type(error).__name__
            print(f'Telegram notification/poll failed ({detail}); will retry in 60s. Terminal reply remains available.',flush=True)
            self.next_attempt=time.time()+60


def setup(path):
    """Pair via a random challenge; never accept an arbitrary first message."""
    path=Path(path).expanduser()
    if path.exists():raise ValueError('Config already exists; use a new path or remove it explicitly before re-pairing')
    token=getpass.getpass('BotFather token (hidden): ').strip()
    bot=api(token,'getMe',{})
    if api(token,'getWebhookInfo',{}).get('url'):
        raise ValueError('This bot has a webhook. Use a new dedicated bot for this loop.')
    code=secrets.token_hex(12)
    print(f'Open https://t.me/{bot["username"]}, press Start, then send this exact message:\n/pair {code}',flush=True)
    deadline=time.monotonic()+300;offset=0
    while time.monotonic()<deadline:
        for update in api(token,'getUpdates',dict(offset=offset,timeout=0,allowed_updates=['message'])):
            offset=update['update_id']+1;m=update.get('message',{});chat=m.get('chat',{});sender=m.get('from',{})
            if (m.get('text')=='/pair '+code and chat.get('type')=='private' and
                sender.get('id')==chat.get('id') and not sender.get('is_bot',False)):
                path.parent.mkdir(parents=True,exist_ok=True)
                fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
                with os.fdopen(fd,'w') as f:
                    json.dump(dict(token=token,chat_id=chat['id'],user_id=sender['id']),f);f.write('\n')
                print(f'Paired. Config saved privately to {path}. Enable --telegram when restarting the supervisor.')
                return
        time.sleep(2)
    raise TimeoutError('Pairing timed out; no configuration saved')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=str(DEFAULT_CONFIG))
    args=parser.parse_args()
    try:setup(args.config)
    except (RuntimeError,ValueError,OSError,TimeoutError) as error:
        raise SystemExit(str(error)) from None
