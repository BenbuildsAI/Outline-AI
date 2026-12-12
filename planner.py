#!/usr/bin/env python3
"""Outline terminal client. Shares the local model server with the HTML app."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from urllib.request import Request, urlopen
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parent
BASE = 'http://127.0.0.1:' + os.environ.get('PLANNER_PORT', '8765')
PYTHON = ROOT / 'mlx-env/bin/python'
HELP = '''/new         Start a new chat
/chats       List saved terminal chats
/open ID     Open a saved chat (ID shown by /chats)
/delete      Delete the current chat, after confirmation
/save        Export this chat to Markdown
/plan        Generate and export a project plan
/quit        Save and exit (the HTML app stays available)
/help        Show commands
Ctrl+C during a response stops receiving it.'''
PLAN = 'Create an up-to-date project plan from our conversation for handing to a coding assistant. Include scope, milestones, acceptance criteria, next steps, and unresolved questions.'

def ensure_server():
    def ready():
        try:
            with urlopen(BASE + '/api/status', timeout=2) as r:
                return json.load(r).get('ready') is True
        except Exception:
            return False
    if ready():
        return
    print('Starting your local model…', flush=True)
    with (ROOT / 'server.log').open('ab') as log:
        process = subprocess.Popen([str(PYTHON), '-B', str(ROOT / 'server.py')],
                                   cwd=str(ROOT), stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=log, start_new_session=True)
    for _ in range(90):
        if ready():
            return
        if process.poll() is not None:
            break
        time.sleep(1)
    raise RuntimeError('Could not start the model. See server.log in this folder.')

def stream(messages):
    request = Request(BASE + '/api/chat', data=json.dumps({'messages': messages[-17:]}).encode(),
                      headers={'Content-Type': 'application/json'})
    try:
        with urlopen(request, timeout=180) as response:
            done = False
            for line in response:
                event = json.loads(line)
                if 'error' in event:
                    raise RuntimeError(event['error'])
                if 'delta' in event:
                    yield event['delta']
                if event.get('done'):
                    done = True
                    break
            if not done:
                raise RuntimeError('The response connection ended early.')
    except HTTPError as exc:
        raise RuntimeError(json.load(exc).get('error', str(exc))) from exc

def load(path):
    messages = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(messages, list) or any(not isinstance(m, dict) or
        m.get('role') not in ('user', 'assistant') or not isinstance(m.get('content'), str) for m in messages):
        raise ValueError('Invalid chat file')
    return messages

def save(session, messages):
    if not messages:
        return
    path = ROOT / f'chat-{session}.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(messages, indent=2), encoding='utf-8')
    temp.replace(path)

def export(session, messages):
    path = ROOT / f'chat-{session}.md'
    path.write_text('\n\n'.join(f"## {m['role'].title()}\n\n{m['content']}" for m in messages), encoding='utf-8')
    print(f'Exported: {path}')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', type=Path, help='Resume a JSON transcript as a new chat')
    args = parser.parse_args()
    session, messages = uuid.uuid4().hex, []
    try:
        if args.resume:
            messages = load(args.resume)
        ensure_server()
    except Exception as exc:
        print(f'Cannot start Outline: {exc}', file=sys.stderr)
        return 1
    print('\nOUTLINE  /  LOCAL AI\nLlama 3.2 · 3B · MLX\n')
    print('Type a message to start. /help shows commands.')
    print(f'HTML interface: {BASE}\nTerminal and browser chats are saved separately.')
    while True:
        try:
            request = input('\nYou › ').strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not request:
            continue
        try:
            if request == '/quit':
                break
            if request == '/help':
                print(HELP)
            elif request == '/new':
                save(session, messages)
                session, messages = uuid.uuid4().hex, []
                print('New chat.')
            elif request == '/chats':
                paths = sorted(ROOT.glob('chat-*.json'), key=lambda p: p.stat().st_mtime, reverse=True)
                if not paths:
                    print('No saved terminal chats yet.')
                for path in paths:
                    try:
                        history = load(path)
                        title = next((m['content'] for m in history if m['role'] == 'user'), 'Empty chat')
                        print(f'{path.stem[5:]}  {title[:65]!r}')
                    except (ValueError, OSError):
                        print(f'{path.name}: unreadable')
            elif request.startswith('/open '):
                ident = request[6:].strip()
                if len(ident) != 32 or any(c not in '0123456789abcdef' for c in ident):
                    print('Use the full ID from /chats.')
                    continue
                restored = load(ROOT / f'chat-{ident}.json')
                save(session, messages)
                session, messages = ident, restored
                for m in messages:
                    print(f"\n{m['role'].title()} › {m['content']}")
            elif request == '/delete':
                if input('Delete this chat and its Markdown export? Type yes: ').strip().lower() == 'yes':
                    for suffix in ('.json', '.md', '-plan.md'):
                        (ROOT / f'chat-{session}{suffix}').unlink(missing_ok=True)
                    session, messages = uuid.uuid4().hex, []
                    print('Deleted. Started a new chat.')
            elif request == '/save':
                save(session, messages)
                export(session, messages)
            elif request.startswith('/') and request != '/plan':
                print('Unknown command. Type /help.')
            else:
                user = {'role': 'user', 'content': PLAN if request == '/plan' else request}
                text = ''
                print('\nOutline › ', end='', flush=True)
                try:
                    for delta in stream(messages + [user]):
                        text += delta
                        print(delta, end='', flush=True)
                    if not text.strip():
                        raise RuntimeError('The model returned an empty response.')
                except (KeyboardInterrupt, Exception) as exc:
                    print(f'\n[Interrupted: {exc or "stopped"}]')
                    if text:
                        messages.extend([user, {'role': 'assistant', 'content': text + '\n[Response interrupted]'}])
                        save(session, messages)
                    continue
                print()
                messages.extend([user, {'role': 'assistant', 'content': text}])
                save(session, messages)
                if request == '/plan':
                    path = ROOT / f'chat-{session}-plan.md'
                    path.write_text(text, encoding='utf-8')
                    print(f'Plan exported: {path}')
        except KeyboardInterrupt:
            print('\nCancelled.')
        except Exception as exc:
            print(f'Error: {exc}')
    save(session, messages)
    print('\nGoodbye. Your saved chats are in this folder.')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
