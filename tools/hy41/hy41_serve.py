#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_serve.py: OpenAI-style server in front of the Hy4.1 Flash engine (hy41_engine --serve). Started by vegajet-hy41 through gpuq. One answer at a time, others wait in line.
The model writes its best word every time: temperature and top_p are accepted and have no effect."""
import argparse, json, os, queue, signal, subprocess, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from hy41_text import Chat, Parser, Tokenizer
H = os.path.dirname(os.path.realpath(__file__)); NAME = 'hy4.1-flash'
p = argparse.ArgumentParser(); p.add_argument('--port', type=int, default=8100); p.add_argument('--ctx', type=int, default=1048576); p.add_argument('--stock', action='store_true'); p.add_argument('--no-drafts', action='store_true')
p.add_argument('--work-dir', default=os.environ.get('VEGAJET_HY41_WORK', H + '/weights'))
p.add_argument('--prefix-ram', action='store_true', help='allow per-session, process-local prompt checkpoints')
p.add_argument('--engine', default=H + '/hy41_flash'); p.add_argument('--mod', default=H); p.add_argument('--more', default=''); a = p.parse_args()
W = a.work_dir; X = W + '/Hy4.1-flash-IQ3_S'
UP = time.time(); T = Tokenizer(); C = Chat(); END = T.special['<｜hy_end:opensource｜>']; STOPS = [END, T.special['<｜hy_start:opensource｜>']]


def heat():
    """Hottest memory and junction, as guarded.py wrote them for the engine, which pauses by itself before the guard has to stop it."""
    try: return [int(x) for x in open(os.environ['HY41_HEAT']).read().split()]
    except (KeyError, OSError, ValueError): return None


class Engine:
    def __init__(self):
        self.lock = threading.Lock(); self.context = 0; self.jobs = {}; self.gone = threading.Event(); self.waiting = 0; self.last = {}

    def start(self):
        arm = open(a.mod + '/arm.txt').read().strip(); far = ['--cache', 'q8' if a.ctx <= 262144 else CACHE]
        ci, co = os.pipe(); ei, eo = os.pipe(); lists = ','.join(f'{a.mod}/{n}.txt' for n in ('one-base', 'k-attn', 'k-en3', 'k-walk', 'k-en3-rt', 'k-exp', 'k-one'))
        env = {**os.environ, 'VJ_HY41_RMP': '1', 'VJ_HY41_FAR_ONE': '1', 'VJ_HY41_FAR_QUERY': '1', 'VJ_HY41_DIRECT': '4', 'VJ_HY41_LOAD': 'fast', 'VJ_CODE_VRAM': '1', 'VJ_VRAM_KERNARG': '1'}
        if not a.stock and os.path.isdir(W + '/overlay'): env.update(LD_PRELOAD=a.mod + '/overlay.so', HY41_OVERLAY_BASE=X + '-00001-of-00002.gguf', HY41_OVERLAY_DIR=W + '/overlay', HY41_OVERLAY_NEED='1')
        cmd = [a.engine, '--model', X + '-00001-of-00002.gguf', '--table', X + '-00002-of-00002.gguf', '--table-copy', W + '/engram/layer1-prefix.bin', '--mod', a.mod + '/mod', '--prompt-mod', a.mod + '/pmod', '--prompt-way', '31', '--prompt-rows', '128',
               '--context', str(a.ctx), *(far if a.ctx > 2048 else []), '--router-bf16', '--code-list', lists, '--draft', W + '/dfly2.1/model-00132-of-00132.safetensors', '--draft-q8', W + '/dfly2.1/dfly2.1-q8_0.safetensors',
               '--spec-conf', '0.80', '--arm', arm, '--serve', f'{ci}:{eo}', *a.more.split()]
        self.p = subprocess.Popen(cmd, env=env, pass_fds=(ci, eo), stdin=subprocess.DEVNULL); os.close(ci); os.close(eo); self.to = os.fdopen(co, 'w', buffering=1); self.frm = os.fdopen(ei, 'r')
        threading.Thread(target=self.listen, daemon=True).start()

    def listen(self):
        shown = 0
        for l in self.frm:
            w = l.split()
            if w[0] == 'READY': self.context = int(w[1]); print(f'ready on http://127.0.0.1:{a.port}, context {self.context}, {"stock" if a.stock else "uncensored"} weights', flush=True)
            else:
                if w[0] == 'READ' and time.time() - shown > 5: shown = time.time(); print(time.strftime('%H:%M:%S'), f'reading {w[2]} of {w[3]}, {float(w[4])/1000:.1f} s, heat {heat()}', flush=True)
                q = self.jobs.get(w[1])
                if q: q.put(w)
        self.gone.set()
        for q in list(self.jobs.values()): q.put(['END', '', 'gone', '0', '0', '0', '0'])

    def ask(self, ids, new, drafts, policy=''):
        """Lines of the engine for one request; the caller closes the generator to give up."""
        self.waiting += 1
        try: self.lock.acquire()
        finally: self.waiting -= 1
        i = uuid.uuid4().hex[:12]; q = self.jobs[i] = queue.Queue(); done = False
        try:
            if self.gone.is_set(): yield ['END', i, 'gone', '0', '0', '0', '0']; return
            self.to.write(f'GEN {i} {new} {int(drafts)} {",".join(map(str, STOPS))} {len(ids)} {" ".join(map(str, ids))}{policy}\n')
            while not done:
                try: w = q.get(timeout=2)
                except queue.Empty: w = ['WAIT']                # lets the caller see that its client is gone
                done = w[0] == 'END'; yield w
        finally:
            if not done and not self.gone.is_set():
                try:
                    self.to.write(f'STOP {i}\n')
                    while q.get()[0] != 'END': pass
                except (OSError, ValueError): pass
            self.jobs.pop(i, None); self.lock.release()


CACHE = 'q5'; E = Engine()
PAGE = open(H + '/page.html', 'rb').read()


class Bad(Exception):
    pass


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(self, *_): pass

    def reply(self, code, body, kind='application/json'):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code); self.send_header('Content-Type', kind); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def error(self, code, text): self.reply(code, {'error': {'message': text, 'type': 'invalid_request_error' if code < 500 else 'server_error', 'code': code}})

    def do_GET(self):
        u = self.path.split('?')[0]
        if u == '/': self.reply(200, PAGE, 'text/html; charset=utf-8')
        elif u == '/health': self.reply(200 if E.context and not E.gone.is_set() else 503, {'status': 'ok' if E.context else 'loading', 'model': NAME, 'context': E.context, 'weights': 'stock' if a.stock else 'uncensored', 'waiting': E.waiting, 'temperature': heat(), 'last': E.last, 'up_seconds': int(time.time() - UP)})
        elif u == '/v1/models': self.reply(200, {'object': 'list', 'data': [{'id': NAME, 'object': 'model', 'owned_by': 'vegajet', 'context_length': E.context, 'max_model_len': E.context}]})
        else: self.error(404, 'no such page')

    def do_POST(self):
        try:
            n = int(self.headers.get('Content-Length') or 0)
            if not 0 < n <= 64 << 20: raise Bad('a JSON body of at most 64 MiB is needed')
            # a page of another origin must not use the model through the browser
            o = self.headers.get('Origin')
            if o and o.split('://')[-1] not in (f'127.0.0.1:{a.port}', f'localhost:{a.port}'): self.close_connection = True; return self.error(403, 'other origin')
            q = json.loads(self.rfile.read(n)); u = self.path.split('?')[0]
            if not isinstance(q, dict): raise Bad('a JSON object is needed')
            if not E.context: return self.error(503, 'the model is still loading')
            if u not in ('/v1/chat/completions', '/v1/completions'): return self.error(404, 'no such page')
            self.answer(q, u.endswith('chat/completions'))
        except (Bad, ValueError, KeyError, TypeError) as e: self.error(400, str(e) or repr(e))
        except (BrokenPipeError, ConnectionResetError): self.close_connection = True
        except Exception as e:
            if type(e).__module__.startswith('jinja2'): return self.error(400, 'messages: ' + str(e))
            raise

    def answer(self, q, chat):
        t0 = time.time(); tools = q.get('tools') if q.get('tool_choice') != 'none' else None; stops = q.get('stop') or []; stops = [stops] if isinstance(stops, str) else [s for s in stops if s]
        if q.get('n', 1) != 1: raise Bad('n must be 1')
        if chat:
            e = q.get('reasoning_effort') or (q.get('chat_template_kwargs') or {}).get('reasoning_effort') or ('no_think' if (q.get('chat_template_kwargs') or {}).get('enable_thinking') is False else 'high'); e = 'no_think' if e in ('no_think', 'none', 'off', 'minimal') else 'high'
            if not q.get('messages'): raise Bad('messages are missing')
            text = C.render(q['messages'], tools, e); ids = T.encode(text); think = text.endswith('<think:opensource>')
        else:
            text = q['prompt']; ids = text if isinstance(text, list) and all(isinstance(i, int) for i in text) else T.encode(text if isinstance(text, str) else Bad); think = False
            if not ids: raise Bad('the prompt is empty')
        cache = q.get('prefix_cache', 'live')
        session = q.get('cache_session')
        if cache not in ('off', 'live', 'ram') or (cache == 'ram' and not a.prefix_ram):
            raise Bad('prefix_cache must be live, off, or ram with --prefix-ram')
        if session is not None and (not isinstance(session, str) or not 1 <= len(session.encode()) <= 32):
            raise Bad('cache_session must be a nonempty string of up to 32 bytes')
        if cache == 'ram' and not session:
            raise Bad('ram requires cache_session')
        policy = ' off' if cache == 'off' else (' ' + cache + ':' + session.encode().hex() if session else '')
        room = E.context - len(ids)
        if room < 1: raise Bad(f'the text has {len(ids)} tokens, the context holds {E.context}')
        # Explicit zero is invalid, not a request for the default budget.
        # Null retains the optional-field behavior; the completion-specific field takes precedence.
        requested = next((q[key] for key in ('max_completion_tokens', 'max_tokens') if q.get(key) is not None),
                         32768 if chat else 256)
        if type(requested) is not int or requested < 1: raise Bad('max_tokens must be an integer of 1 or more')
        new = min(room, requested)
        i = ('chatcmpl-' if chat else 'cmpl-') + uuid.uuid4().hex; made = int(t0); stream = bool(q.get('stream')); P = Parser(T, think, tools); usage = {'prompt_tokens': len(ids), 'completion_tokens': 0, 'total_tokens': len(ids)}
        def chunk(d, end=None, **more):
            c = {'delta': d} if chat else {'text': d.get('content', '')}
            self.wfile.write(b'data: ' + json.dumps({'id': i, 'object': 'chat.completion.chunk' if chat else 'text_completion', 'created': made, 'model': NAME, 'choices': [{'index': 0, **c, 'finish_reason': end}], **more}, ensure_ascii=False).encode() + b'\n\n'); self.wfile.flush()
        if stream: self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.send_header('Cache-Control', 'no-cache'); self.send_header('Connection', 'close'); self.close_connection = True; self.end_headers()
        if stream and chat: chunk({'role': 'assistant', 'content': ''})
        out = {'reasoning': '', 'content': ''}; end = 'stop'; info = {}; held = ''; g = E.ask(ids, new, not a.no_drafts and q.get('drafts', True), policy); first = None; beat = time.time(); made_ids = []
        def put(kind, s):
            nonlocal held
            if kind == 'content' and stops:                    # hold back what may be the start of a stop text
                held += s; at = min((held.find(x) for x in stops if x in held), default=-1)
                if at >= 0: s, held = held[:at], None
                else: k = next((k for k in range(min(len(held), max(map(len, stops)) - 1), 0, -1) if any(x.startswith(held[-k:]) for x in stops)), 0); s, held = held[:len(held) - k], held[len(held) - k:]
            out[kind] += s
            if stream and s: chunk({'reasoning_content' if kind == 'reasoning' else 'content': s})
            return held is not None
        try:
            for w in g:
                if w[0] == 'START': info.update(reused_tokens=int(w[2]), prompt_ms=int(w[3]), prefix_source=w[4] if len(w) > 4 else ('live' if int(w[2]) else 'miss'))
                elif w[0] == 'TOK':
                    first = first or time.time(); go = True
                    for t in map(int, w[2:]):
                        if t in STOPS: continue
                        usage['completion_tokens'] += 1; made_ids.append(t)
                        for kind, v in P.feed(t):
                            if kind == 'tool':
                                if stream: chunk({'tool_calls': [v]})
                            else:
                                go = put(kind, v)
                                if not go: break
                        # Count the sampled token completing the delimiter, but never consume
                        # later tokens from the same verifier batch (including tool-call pieces).
                        if not go: break
                    if not go: break
                elif w[0] == 'END':
                    if w[2] in ('gone', 'error'): raise RuntimeError('the engine has ended' if w[2] == 'gone' else 'the engine refused the request')
                    end = 'length' if w[2] == 'length' else 'stop'; info.update(rounds=int(w[3]), drafts_offered=int(w[4]), drafts_taken=int(w[5]), decode_ms=float(w[6]))
                if stream and time.time() - beat > 5: self.wfile.write(b': ' + ' '.join(w[:1] + w[2:4]).encode() + b'\n\n'); self.wfile.flush(); beat = time.time()
        except RuntimeError as e:
            if stream: self.wfile.write(b'data: ' + json.dumps({'error': {'message': str(e)}}).encode() + b'\n\n')
            else: self.error(502, str(e))
            return
        finally: g.close()
        for kind, v in P.end():
            if held is not None: put(kind, v)
        if held: out['content'] += held; stream and chunk({'content': held})
        if P.calls: end = 'tool_calls'
        n = usage['completion_tokens']; usage['total_tokens'] += n; usage['prompt_tokens_details'] = {'cached_tokens': info.get('reused_tokens', 0)}
        if first is not None: info['first_token_ms'] = round((first - t0) * 1000, 2)
        if info.get('decode_ms') and n > 1: info['tokens_per_second'] = round(1000 * (n - 1) / info['decode_ms'], 1)
        if info.get('prompt_ms'): info['prompt_tokens_per_second'] = round(1000 * (len(ids) - info['reused_tokens']) / info['prompt_ms'], 1)
        E.last = {'prompt_tokens': len(ids), 'completion_tokens': n, **info}; print(time.strftime('%H:%M:%S'), json.dumps(E.last), flush=True)
        if stream:
            chunk({}, end, usage=usage, timings=info); self.wfile.write(b'data: [DONE]\n\n'); self.wfile.flush(); return
        m = {'role': 'assistant', 'content': out['content'] or (None if P.calls else '')}
        if out['reasoning']: m['reasoning_content'] = out['reasoning']
        if P.calls: m['tool_calls'] = [{k: v for k, v in c.items() if k != 'index'} for c in P.calls]
        self.reply(200, {'id': i, 'object': 'chat.completion' if chat else 'text_completion', 'created': made, 'model': NAME, 'choices': [{'index': 0, **({'message': m} if chat else {'text': out['content']}), 'finish_reason': end}], 'usage': usage, 'timings': info, **({'token_ids': made_ids} if q.get('return_token_ids') else {})})


class Server(ThreadingHTTPServer):
    daemon_threads = True; request_queue_size = 64


S = Server(('127.0.0.1', a.port), Handler); threading.Thread(target=S.serve_forever, daemon=True).start(); E.start()
for s in (signal.SIGINT, signal.SIGTERM): signal.signal(s, lambda *_: E.p.poll() is None and E.p.send_signal(signal.SIGINT))
while True:
    try: rc = E.p.wait(); break
    except KeyboardInterrupt: pass
E.gone.set(); print(f'engine ended with {rc}', flush=True); time.sleep(.3); sys.exit(rc)
