#!/usr/bin/env python3
"""Serve Outline and a local MLX model on loopback only."""
import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
import json
from queue import Queue
from threading import Event
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
MODEL = Path.home() / '.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e'
PORT = int(os.environ.get('PLANNER_PORT', '8765'))
SYSTEM = '''You are Outline, a practical project planning assistant. Answer the user's actual question and help them develop their project. Be concise, specific, and honest about uncertainty. Ask at most one or two clarifying questions when needed. Offer concrete milestones, tradeoffs, and acceptance criteria when useful. Do not repeat a generic template. You have no tools, filesystem access, or web access. Never claim to have executed actions.'''
# Keep all model initialization and inference on the same dedicated thread.
worker = ThreadPoolExecutor(max_workers=1)

def initialize():
    global model, tokenizer, stream_generate
    from mlx_lm import load, stream_generate
    model, tokenizer = load(str(MODEL))

def answer(messages, events, cancelled):
    history = [{'role': 'system', 'content': SYSTEM}] + messages
    tokens = tokenizer.apply_chat_template(history, add_generation_prompt=True)
    while len(tokens) > 6000 and len(history) > 2:
        history.pop(1)
        if len(history) > 2 and history[1]['role'] == 'assistant':
            history.pop(1)
        tokens = tokenizer.apply_chat_template(history, add_generation_prompt=True)
    if len(tokens) > 6000:
        raise ValueError('This message is too long. Please shorten it.')
    for chunk in stream_generate(model, tokenizer, prompt=tokens, max_tokens=1200):
        if cancelled.is_set():
            break
        if chunk.text:
            events.put({'delta': chunk.text})

def produce(messages, events, cancelled):
    try:
        answer(messages, events, cancelled)
        events.put({'done': True})
    except Exception as exc:
        events.put({'error': str(exc)})

class Handler(BaseHTTPRequestHandler):
    def send(self, status, data, mime='application/json'):
        body = json.dumps(data).encode() if mime == 'application/json' else data
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if self.path in ('/', '/index.html'):
            self.send(200, (ROOT / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        elif self.path == '/api/status':
            self.send(200, {'ready': True, 'model': 'Llama 3.2 · 3B · 4-bit'})
        else:
            self.send(404, {'error': 'Not found'})

    def do_POST(self):
        if self.path != '/api/chat':
            return self.send(404, {'error': 'Not found'})
        if self.headers.get('Origin') not in (None, f'http://127.0.0.1:{PORT}', f'http://localhost:{PORT}'):
            return self.send(403, {'error': 'Open the app from its localhost URL.'})
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 100000:
                raise ValueError('Message payload must be under 100 KB.')
            messages = json.loads(self.rfile.read(length)).get('messages')
            if not isinstance(messages, list) or not messages or len(messages) > 100:
                raise ValueError('Provide a conversation with 1–100 messages.')
            if any(not isinstance(m, dict) or m.get('role') not in ('user', 'assistant') or not isinstance(m.get('content'), str) for m in messages):
                raise ValueError('Invalid conversation format.')
            events, cancelled = Queue(), Event()
            self.send_response(200)
            self.send_header('Content-Type', 'application/x-ndjson; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.close_connection = True
            worker.submit(produce, messages, events, cancelled)
            try:
                while True:
                    event = events.get()
                    self.wfile.write((json.dumps(event) + '\n').encode())
                    self.wfile.flush()
                    if 'done' in event or 'error' in event:
                        break
            except (BrokenPipeError, ConnectionResetError):
                cancelled.set()
        except (ValueError, TypeError) as exc:
            self.send(400, {'error': str(exc)})
        except Exception as exc:
            print(f'Generation failed: {exc}', flush=True)
            self.send(500, {'error': 'Model generation failed. Check the server terminal.'})

if __name__ == '__main__':
    print('Loading local Llama model…', flush=True)
    worker.submit(initialize).result()
    server = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)
    print(f'Outline ready: http://127.0.0.1:{PORT}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        worker.shutdown()
