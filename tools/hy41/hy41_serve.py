#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""OpenAI and Anthropic wire formats over one greedy Hy4.1 Flash generation path.
One answer at a time, others wait in line. Started through the guarded launcher."""
import argparse, json, os, queue, select, signal, subprocess, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from hy41_text import Chat, Parser, Tokenizer, TemplateTokenCache, ToolError, ToolPolicy, strict_json
H = os.path.dirname(os.path.realpath(__file__)); NAME = 'hy4.1-flash'
p = argparse.ArgumentParser(); p.add_argument('--port', type=int, default=8100); p.add_argument('--ctx', type=int, default=1048576); p.add_argument('--stock', action='store_true'); p.add_argument('--no-drafts', action='store_true')
p.add_argument('--work-dir', default=os.environ.get('VEGAJET_HY41_WORK', H + '/weights'))
p.add_argument('--prefix-ram', action='store_true', help='allow per-session, process-local prompt checkpoints')
p.add_argument('--engine', default=H + '/hy41_flash'); p.add_argument('--mod', default=H); p.add_argument('--more', default=''); a = p.parse_args()
W = a.work_dir; X = W + '/Hy4.1-flash-IQ3_S'
UP = time.time(); T = Tokenizer(); C = Chat(tokenizer=T); END = T.special['<｜hy_end:opensource｜>']; STOPS = [END, T.special['<｜hy_start:opensource｜>']]


TEMPLATES = TemplateTokenCache(T)
TEMPLATE_KEY = 'X-VJ-Template-Key'


def heat():
    """Only a committed pulse is a temperature observation. Read the held inode."""
    import stat
    try:
        path = os.environ['HY41_HEAT']
        if 'HY41_PULSE_SOCKET' not in os.environ:
            with open(path) as source:
                return [int(x) for x in source.read().split()]
        deadline = time.monotonic_ns() + 10_000_000
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            while True:
                meta = os.fstat(fd)
                if (not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.geteuid()
                        or not 0 < meta.st_size < 96):
                    return None
                mode = stat.S_IMODE(meta.st_mode)
                if mode == 0o400:
                    break
                if mode != 0o600 or time.monotonic_ns() >= deadline:
                    return None
                time.sleep(.00005)
            data = os.read(fd, 96)
            final = os.fstat(fd)
            if (len(data) != meta.st_size or final.st_size != meta.st_size
                    or final.st_mtime_ns != meta.st_mtime_ns or final.st_uid != meta.st_uid
                    or final.st_mode != meta.st_mode):
                return None
        finally:
            os.close(fd)
        parts = data.removesuffix(b'\n').split(b' ')
        if len(parts) != 5 or any(not part.isdigit() or part.startswith(b'0') and len(part)>1 for part in parts):
            return None
        m,j,vr,p,t = map(int, parts)
        if (0 < m < 75 and 0 < j < 95 and 0 < vr < 133 and p in (0,1)
                and t > 0 and 0 <= time.monotonic_ns() - t <= 750_000_000):
            return [m,j,vr,p,t]
        return None
    except (KeyError, OSError, ValueError):
        return None


class Engine:
    def __init__(self):
        self.lock = threading.Lock(); self.context = 0; self.jobs = {}; self.gone = threading.Event(); self.waiting = 0; self.last = {}

    def start(self):
        if not a.stock:
            for path in (a.mod + '/overlay.so', W + '/overlay/overlay.bin', W + '/overlay/overlay.tsv'):
                if not os.path.isfile(path) or not os.path.getsize(path):
                    raise SystemExit('Missing overlay asset: ' + path + ' (use --stock for the unmodified model)')
        arm = open(a.mod + '/arm.txt').read().strip(); far = ['--cache', 'q8' if a.ctx <= 262144 else CACHE]
        ci, co = os.pipe(); ei, eo = os.pipe(); lists = ','.join(f'{a.mod}/{n}.txt' for n in ('one-base', 'k-attn', 'k-en3', 'k-walk', 'k-en3-rt', 'k-exp', 'k-one'))
        env = {**os.environ, 'VJ_HY41_RMP': '1', 'VJ_HY41_FAR_ONE': '1', 'VJ_HY41_FAR_QUERY': '1', 'VJ_HY41_DIRECT': '4', 'VJ_HY41_LOAD': 'fast', 'VJ_CODE_VRAM': '1', 'VJ_VRAM_KERNARG': '1'}
        if not a.stock: env.update(LD_PRELOAD=a.mod + '/overlay.so', HY41_OVERLAY_BASE=X + '-00001-of-00002.gguf', HY41_OVERLAY_DIR=W + '/overlay', HY41_OVERLAY_NEED='1')
        cmd = [a.engine, '--model', X + '-00001-of-00002.gguf', '--table', X + '-00002-of-00002.gguf', '--table-copy', W + '/engram/layer1-prefix.bin', '--mod', a.mod + '/mod', '--prompt-mod', a.mod + '/pmod', '--prompt-way', '31', '--prompt-rows', '128',
               '--context', str(a.ctx), *(far if a.ctx > 2048 else []), '--router-bf16', '--code-list', lists, '--draft', W + '/dfly2.1/model-00132-of-00132.safetensors', '--draft-q8', W + '/dfly2.1/dfly2.1-q8_0.safetensors',
               '--spec-conf', '0.80', '--arm', arm, '--serve', f'{ci}:{eo}', *a.more.split()]
        self.p = subprocess.Popen(cmd, env=env, pass_fds=(ci, eo), stdin=subprocess.DEVNULL); os.close(ci); os.close(eo); self.to = os.fdopen(co, 'w', buffering=1); self.frm = os.fdopen(ei, 'r')
        threading.Thread(target=self.listen, daemon=True).start()

    def listen(self):
        shown = 0
        try:
            for line in self.frm:
                w = line.split()
                if len(w) < 2:
                    raise RuntimeError('invalid engine frame')
                if w[0] == 'READY':
                    if int(w[1]) != a.ctx:
                        raise RuntimeError('native context differs from requested context')
                    self.context = int(w[1])
                    print(f'ready on http://127.0.0.1:{S.server_port}, context {self.context}, {"stock" if a.stock else "uncensored"} weights', flush=True)
                else:
                    if w[0] == 'READ' and time.time() - shown > 5:
                        shown = time.time()
                        print(time.strftime('%H:%M:%S'), f'reading {w[2]} of {w[3]}, {float(w[4])/1000:.1f} s, heat {heat()}', flush=True)
                    q = self.jobs.get(w[1])
                    if q: q.put(w)
        except (ValueError, IndexError, RuntimeError, OSError) as exc:
            print('engine protocol failure:', exc, file=sys.stderr)
            if self.p.poll() is None:
                self.p.send_signal(signal.SIGINT)
        finally:
            self.gone.set()
            for q in list(self.jobs.values()):
                q.put(['END', '', 'gone', '0', '0', '0', '0'])

    def ask(self, ids, new, drafts, policy='', check_client=lambda: None, timings=None):
        """Lines of the engine for one request; the caller closes the generator to give up."""
        queued = time.monotonic()
        self.waiting += 1
        try:
            while not self.lock.acquire(timeout=.2):
                check_client()
        finally:
            self.waiting -= 1
        if timings is not None:
            timings['queue_ms'] = round((time.monotonic() - queued) * 1000, 3)
        i = uuid.uuid4().hex[:12]; q = self.jobs[i] = queue.Queue(); done = True
        try:
            if self.gone.is_set(): yield ['END', i, 'gone', '0', '0', '0', '0']; return
            check_client()
            done = False
            self.to.write(f'GEN {i} {new} {int(drafts)} {",".join(map(str, STOPS))} {len(ids)} {" ".join(map(str, ids))}{policy}\n')
            while not done:
                try: w = q.get(timeout=.25)
                except queue.Empty: w = ['WAIT']                # lets the caller see that its client is gone
                done = w[0] == 'END'; yield w
        finally:
            if not done and not self.gone.is_set():
                try:
                    self.to.write(f'STOP {i}\n')
                    while True:
                        w = q.get()
                        if w[0] == 'END':
                            break
                        if w[0] == 'TOK' and timings is not None:
                            timings['discarded'] = timings.get('discarded', 0) + len(w) - 2
                except (OSError, ValueError): pass
            self.jobs.pop(i, None); self.lock.release()


CACHE = 'q5'; E = Engine()
PAGE = open(H + '/page.html', 'rb').read()


class Bad(Exception):
    pass


def history_options(q, effort):
    """Prepare only caller-supplied assistant history. Never read a previous request."""
    mode = q.get('reasoning_history', 'template')
    if mode not in ('template', 'preserve', 'strip'):
        raise Bad('reasoning_history must be template, preserve, or strip')
    messages = q.get('messages')
    if not messages or not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise Bad('messages must be a nonempty list of objects')
    native = q.get('chat_template_kwargs', {})
    options = {}
    if 'preserved_thinking' in native:
        if mode != 'template' or type(native['preserved_thinking']) is not bool:
            raise Bad('preserved_thinking requires a boolean and template history mode')
        options['preserved_thinking'] = native['preserved_thinking']
    if mode == 'preserve':
        options['preserved_thinking'] = True
    if options.get('preserved_thinking') and effort == 'no_think':
        raise Bad('the HY template cannot preserve reasoning in no_think mode')
    if mode == 'strip':
        # The template flag alone retains reasoning after the last user turn.
        messages = [{k: v for k, v in m.items() if k not in ('reasoning', 'reasoning_content')}
                    if m.get('role') == 'assistant' else m for m in messages]
        options['preserved_thinking'] = False
    return messages, options


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(self, *_): pass

    def reply(self, code, body, kind='application/json', template_key=None):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        if code == 405:
            self.send_header('Allow', 'POST')
        if code == 200 and template_key:
            self.send_header(TEMPLATE_KEY, template_key)
            self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Type', kind); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def error(self, code, text):
        if self.path.partition('?')[0] == '/v1/messages':
            kind = {404: 'not_found_error', 503: 'overloaded_error'}.get(
                code, 'invalid_request_error' if code < 500 else 'api_error')
            return self.reply(code, {'type': 'error', 'error': {'message': text, 'type': kind}})
        self.reply(code, {'error': {'message': text, 'type': 'invalid_request_error' if code < 500 else 'server_error',
                                    'param': None, 'code': code}})

    def do_GET(self):
        u = self.path.split('?')[0]
        if u == '/': self.reply(200, PAGE, 'text/html; charset=utf-8')
        elif u == '/health':
            frame = heat()
            invalid = frame is None and 'HY41_PULSE_SOCKET' in os.environ
            ok = E.context and not E.gone.is_set() and not invalid
            self.reply(200 if ok else 503, {
                'status': 'ok' if ok else ('loading' if not E.context and not invalid else 'unavailable'),
                'model': NAME, 'context': E.context, 'active_slots': 1, 'parked_slots': 0,
                'weights': 'stock' if a.stock else 'uncensored', 'waiting': E.waiting,
                'reasoning_effort_default': 'max', 'effort_levels': ['max', 'high', 'medium', 'low', 'off'],
                'temperature': frame, 'last': E.last, 'up_seconds': int(time.time() - UP)})
        elif u == '/v1/models': self.reply(200, {'object': 'list', 'data': [{'id': NAME, 'object': 'model', 'created': int(UP), 'owned_by': 'vegajet', 'context_length': E.context, 'max_model_len': E.context, 'reasoning_effort_default': 'max', 'effort_levels': ['max', 'high', 'medium', 'low', 'off']}]})
        elif u in ('/v1/chat/completions', '/v1/messages', '/v1/completions'):
            self.error(405, 'use POST for this endpoint')
        else: self.error(404, 'no such page')

    def do_POST(self):
        try:
            if len(self.headers.get_all('Content-Length', [])) != 1 or 'Transfer-Encoding' in self.headers:
                self.close_connection = True
                raise Bad('expected one Content-Length')
            length = self.headers['Content-Length'].strip()
            n = int(length) if len(length) <= 20 and length.isascii() and length.isdecimal() else 0
            if not 0 < n <= 64 << 20:
                self.close_connection = True
                raise Bad('a JSON body of at most 64 MiB is needed')
            # a page of another origin must not use the model through the browser
            o = self.headers.get('Origin')
            if o and o.split('://')[-1] not in (f'127.0.0.1:{a.port}', f'localhost:{a.port}'): self.close_connection = True; return self.error(403, 'other origin')
            q = strict_json(self.rfile.read(n)); u = self.path.split('?')[0]
            if not isinstance(q, dict): raise Bad('a JSON object is needed')
            if not E.context: return self.error(503, 'the model is still loading')
            if u == '/v1/messages':
                try:
                    import hy41_messages
                    wire = hy41_messages.Messages(NAME)
                except (ImportError, OSError, AttributeError):
                    return self.error(503, 'the Spine Messages bridge is unavailable')
                return self.answer(hy41_messages.request(q), True, wire)
            if u not in ('/v1/chat/completions', '/v1/completions'): return self.error(404, 'no such page')
            self.answer(q, u.endswith('chat/completions'))
        except (Bad, ValueError, KeyError, TypeError, RecursionError) as e: self.error(400, str(e) or repr(e))
        except (BrokenPipeError, ConnectionResetError): self.close_connection = True
        except Exception as e:
            if type(e).__module__.startswith('jinja2'): return self.error(400, 'messages: ' + str(e))
            raise

    def answer(self, q, chat, wire=None):
        t0 = time.time()
        stream_options = None
        if chat and 'stream_options' in q:
            stream_options = q['stream_options']
            if (q.get('stream') is not True or not isinstance(stream_options, dict)
                    or not stream_options.keys() <= {'include_usage'}
                    or type(stream_options.get('include_usage', False)) is not bool):
                raise Bad('stream_options requires stream=true and boolean include_usage')
        use_template = q.get('template_cache', False)
        if type(use_template) is not bool or use_template and not chat:
            raise Bad('template_cache requires a chat request and a boolean')
        if use_template and len(self.headers.get_all(TEMPLATE_KEY, [])) > 1:
            raise Bad('multiple template keys')
        template_info = {}
        template_key = None
        choice = q.get('tool_choice', 'auto')
        contract = ToolPolicy(q.get('tools'), choice, q.get('parallel_tool_calls', True))
        tools = q.get('tools') if choice != 'none' else None
        if not chat and tools:
            raise Bad('tools require chat completions')
        retries = q.get('tool_retries', 0)
        if type(retries) is not int or retries not in (0, 1) or retries and not tools:
            raise Bad('tool_retries must be 0, or 1 for a tool request')
        stops = q.get('stop')
        if stops is None:
            stops = []
        if isinstance(stops, str):
            stops = [stops]
        if not isinstance(stops, list) or not all(isinstance(s, str) and s for s in stops):
            raise Bad('stop must be a string or list of nonempty strings')
        if q.get('n', 1) != 1: raise Bad('n must be 1')
        if not chat and 'reasoning_history' in q:
            raise Bad('reasoning_history requires chat completions')
        thinking_budget = None
        repeat_guard = bool(q.get('repeat_loop_guard', False))
        if chat:
            if not isinstance(q.get('chat_template_kwargs', {}), dict):
                raise Bad('chat_template_kwargs must be an object')
            kwargs = q.get('chat_template_kwargs', {})
            extra_body = q.get('extra_body') if isinstance(q.get('extra_body'), dict) else {}
            hdr_effort = (self.headers.get('X-Swarm-Effort') or '').strip().lower()
            raw_e = (hdr_effort or q.get('reasoning_effort') or kwargs.get('reasoning_effort') or (
                'no_think' if kwargs.get('enable_thinking') is False else 'max'))
            raw_e = str(raw_e).strip().lower()
            if raw_e in ('no_think', 'none', 'off', 'minimal'):
                e = 'no_think'
            else:
                e = 'high'
            tb = q.get('thinking_budget', extra_body.get('thinking_budget', kwargs.get('thinking_budget')))
            if tb is not None:
                if type(tb) is not int or tb < 0:
                    raise Bad('thinking_budget must be a non-negative integer')
                if tb == 0:
                    e = 'no_think'
                else:
                    thinking_budget = tb
            elif raw_e == 'low':
                thinking_budget = 2048
            elif raw_e == 'medium':
                thinking_budget = 6144
            messages, options = history_options(q, e)
            before_render = time.perf_counter()
            text = C.render(messages, tools, e, **options)
            before_tokens = time.perf_counter()
            if use_template:
                ids, template_key, reused = TEMPLATES.encode(text, C.identity, tools, self.headers.get(TEMPLATE_KEY))
                template_info['template_tokens_reused'] = reused
            else:
                ids = T.encode(text)
            template_info.update(render_ms=round((before_tokens - before_render) * 1000, 3),
                                 tokenize_ms=round((time.perf_counter() - before_tokens) * 1000, 3))
            if 'reasoning_history' in q:
                template_info.update(reasoning_history=q['reasoning_history'],
                                     rendered_prompt_bytes=len(text.encode('utf-8')))
            think = text.endswith('<think:opensource>')
        else:
            text = q['prompt']
            if isinstance(text, str):
                ids = T.encode(text)
            elif isinstance(text, list) and all(type(i) is int and (i in T.bytes or i in T.names) for i in text):
                ids = text
            else:
                raise Bad('expected prompt text or valid token ids')
            think = False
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
        new = next((q[k] for k in ('max_completion_tokens', 'max_tokens') if q.get(k) is not None),
                   min(room, 32768 if chat else 256))
        if type(new) is not int or new < 1:
            raise Bad('max_tokens must be a positive integer')
        if new > room:
            raise Bad(f'the text has {len(ids)} tokens and {new} were requested, the context holds {E.context}')
        i = ('chatcmpl-' if chat else 'cmpl-') + uuid.uuid4().hex; made = int(t0); stream = bool(q.get('stream'))
        def chunk(d, end=None, **more):
            if wire:
                self.wfile.write(wire.delta(d))
                self.wfile.flush()
                return
            c = {'delta': d} if chat else {'text': d.get('content', '')}
            choices = [] if d is None else [{'index': 0, **c, 'finish_reason': end}]
            body = {'id': i, 'object': 'chat.completion.chunk' if chat else 'text_completion',
                    'created': made, 'model': NAME, 'choices': choices, **more}
            self.wfile.write(b'data: ' + json.dumps(body, ensure_ascii=False).encode() + b'\n\n')
            self.wfile.flush()
        if stream:
            self.send_response(200)
            if template_key:
                self.send_header(TEMPLATE_KEY, template_key)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-cache, no-store')
            self.send_header('Connection', 'close')
            self.close_connection = True
            self.end_headers()
        if stream and chat: chunk({'role': 'assistant', 'content': ''})
        disconnect = select.poll()
        disconnect.register(self.connection, select.POLLERR | select.POLLHUP | select.POLLRDHUP)

        def check_client():
            if disconnect.poll(0):
                raise ConnectionResetError('client disconnected')

        def fail(exc):
            error = {'type': 'invalid_tool_output' if isinstance(exc, ToolError) else 'engine_error',
                     'message': str(exc), 'code': 502}
            if wire:
                body = {'type': 'error', 'error': {'type': 'api_error', 'message': str(exc),
                                                   'code': error['type']}}
                if stream:
                    self.wfile.write(b'event: error\ndata: ' + json.dumps(body).encode() + b'\n\n')
                    self.wfile.flush()
                else:
                    self.reply(502, body)
                return
            if stream:
                self.wfile.write(b'data: ' + json.dumps({'error': error}).encode() + b'\n\ndata: [DONE]\n\n')
                self.wfile.flush()
            else:
                self.reply(502, {'error': error})

        def put(kind, s):
            nonlocal held, stop_sequence
            if kind == 'content' and stops:
                held += s
                at = min((held.find(x) for x in stops if x in held), default=-1)
                if at >= 0:
                    stop_sequence = next(x for x in stops if held.startswith(x, at))
                    s, held = held[:at], None
                else:
                    limit = min(len(held), max(map(len, stops)) - 1)
                    k = next((k for k in range(limit, 0, -1) if any(x.startswith(held[-k:]) for x in stops)), 0)
                    s, held = held[:len(held) - k], held[len(held) - k:]
            out[kind] += s
            if stream and not retries and s:
                chunk({'reasoning_content' if kind == 'reasoning' else 'content': s})

        def checked_batch(frame, terminal, remaining):
            batch = list(map(int, frame[2:]))
            if terminal or any(token in STOPS for token in batch[:-1]):
                raise RuntimeError('engine output followed a stop token')
            eos = bool(batch and batch[-1] in STOPS)
            if eos:
                batch.pop()
            if len(batch) > remaining:
                raise RuntimeError('engine exceeded output budget')
            return batch, eos

        # A retry changes the prompt and counts against the same output budget.
        # Buffer text as well when enabled, so the discarded attempt cannot leak.
        wasted = prior_prompt = prior_cached = 0
        prior_queue = 0.0
        beat = time.time()
        close_think_ids = T.encode('</think:opensource>\n') if think else []
        for attempt in range(retries + 1):
            P = Parser(T, think, contract)
            out = {'reasoning': '', 'content': ''}
            held = ''
            stop_sequence = None
            made_ids = []
            first = end = None
            info = dict(template_info)
            eos = False
            malformed = None
            think_capped = False
            think_tokens = 0
            g = E.ask(ids, new - wasted, not a.no_drafts and q.get('drafts', True),
                      policy, check_client, info)
            try:
                try:
                    for w in g:
                        check_client()
                        if w[0] == 'START':
                            info.update(reused_tokens=int(w[2]), prompt_ms=int(w[3]),
                                        prefix_source=w[4] if len(w) > 4 else ('live' if int(w[2]) else 'miss'))
                        elif w[0] == 'TOK':
                            first = first or time.time()
                            batch, eos = checked_batch(w, eos, new - wasted - len(made_ids))
                            if malformed is not None:
                                made_ids.extend(batch)  # discarded attempt still consumes retry budget
                            else:
                                for pos, t in enumerate(batch):
                                    made_ids.append(t)
                                    try:
                                        pieces = P.feed(t)
                                    except ToolError as exc:
                                        if attempt >= retries:
                                            raise
                                        # Wait for the real terminal status. Cancelled or
                                        # failed requests are never eligible for a retry.
                                        made_ids.extend(batch[pos + 1:])
                                        malformed = exc
                                        break
                                    for kind, v in pieces:
                                        if kind == 'reasoning':
                                            think_tokens += 1
                                        put(kind, v)
                                    if held is None:
                                        info['discarded'] = info.get('discarded', 0) + len(batch) - pos - 1
                                        break
                            if held is None:
                                end = 'stop'
                                break
                            if think and not out['content'] and (
                                    (thinking_budget is not None and think_tokens >= thinking_budget)
                                    or (repeat_guard and len(made_ids) >= 192 and made_ids[-64:] == made_ids[-128:-64] == made_ids[-192:-128])):
                                think_capped = True
                                end = 'length'
                                break
                        elif w[0] == 'END':
                            end = w[2]
                            if end not in ('stop', 'length'):
                                raise RuntimeError('engine interrupted the request: ' + end)
                            info.update(rounds=int(w[3]), drafts_offered=int(w[4]), drafts_taken=int(w[5]),
                                        decode_ms=float(w[6]))
                        if stream and time.time() - beat > 5:
                            self.wfile.write(b': keep-alive\n\n')
                            self.wfile.flush()
                            beat = time.time()
                finally:
                    g.close()  # Drain the first request before a possible retry.
                check_client()
                if think_capped and close_think_ids and not E.gone.is_set():
                    cont_ids = ids + made_ids + close_think_ids
                    cont_room = E.context - len(cont_ids)
                    cont_budget = min(cont_room, 4096, new - wasted - len(made_ids))
                    if cont_budget > 0:
                        info['thinking_capped'] = True
                        P_cont = Parser(T, False, contract)
                        g2 = E.ask(cont_ids, cont_budget, not a.no_drafts and q.get('drafts', True),
                                   policy, check_client, {})
                        end = None
                        begin_cont = len(made_ids)
                        eos_cont = False
                        try:
                            for w2 in g2:
                                check_client()
                                if w2[0] == 'TOK':
                                    b2, eos_cont = checked_batch(w2, eos_cont, cont_budget - (len(made_ids) - begin_cont))
                                    for pos, t2 in enumerate(b2):
                                        made_ids.append(t2)
                                        for kind2, v2 in P_cont.feed(t2):
                                            put(kind2, v2)
                                        if held is None:
                                            info['discarded'] = info.get('discarded', 0) + len(b2) - pos - 1
                                            break
                                    if held is None:
                                        end = 'stop'
                                        break
                                elif w2[0] == 'END':
                                    end = w2[2]
                                    if end not in ('stop', 'length'):
                                        raise RuntimeError('engine interrupted the request: ' + end)
                        finally:
                            g2.close()
                        for kind2, v2 in P_cont.end(end or 'stop'):
                            if kind2 != 'tool' and held is not None:
                                put(kind2, v2)
                        if P_cont.calls:
                            P.calls.extend(P_cont.calls)
                if not end:
                    raise RuntimeError('missing completion status')
                if malformed is not None:
                    raise malformed
                if not think_capped:
                    for kind, v in P.end(end):
                        if kind != 'tool' and held is not None:
                            put(kind, v)
                break
            except ToolError as exc:
                wasted += len(made_ids) + info.get('discarded', 0)
                if attempt >= retries or wasted >= new or held is None or E.gone.is_set():
                    return fail(exc)
                prior_prompt = len(ids)
                prior_cached = info.get('reused_tokens', 0)
                prior_queue = info.get('queue_ms', 0)
                reminder = {'role': 'user', 'content': 'Retry the previous request. Use the complete tool call syntax with only the declared functions and their exact argument schemas.'}
                text = C.render(messages + [reminder], tools, e, **options)
                ids = T.encode(text)
                think = text.endswith('<think:opensource>')
                if len(ids) + new - wasted > E.context:
                    return fail(ToolError('insufficient context for tool retry'))
            except RuntimeError as exc:
                return fail(exc)
            except (ValueError, IndexError):
                return fail(RuntimeError('invalid native response'))

        if held:
            out['content'] += held
            if stream and not retries:
                chunk({'content': held})
        if stream and retries:
            for kind, value in out.items():
                if value:
                    chunk({'reasoning_content' if kind == 'reasoning' else 'content': value})
        if P.calls:
            end = 'tool_calls'
        n = len(made_ids)
        if attempt:
            info.update(tool_retries=attempt, retry_discarded_tokens=wasted, retry_prompt_tokens=prior_prompt,
                        retry_queue_ms=prior_queue, wall_ms=round((time.time() - t0) * 1000, 2))
        usage = {'prompt_tokens': len(ids) + prior_prompt, 'completion_tokens': n + wasted,
                 'total_tokens': len(ids) + prior_prompt + n + wasted,
                 'prompt_tokens_details': {'cached_tokens': info.get('reused_tokens', 0) + prior_cached}}
        if first is not None: info['first_token_ms'] = round((first - t0) * 1000, 2)
        if info.get('decode_ms') and n > 1: info['tokens_per_second'] = round(1000 * (n - 1) / info['decode_ms'], 1)
        if info.get('prompt_ms'): info['prompt_tokens_per_second'] = round(1000 * (len(ids) - info['reused_tokens']) / info['prompt_ms'], 1)
        if chat and 'prompt_ms' in info:
            # Keep HY's new-token denominators. As in core/server.cpp, a
            # zero-duration interval has no measurable rate and reports zero.
            info.update(prefill_ms=info['prompt_ms'], prompt_tok_per_s=info.get('prompt_tokens_per_second', 0),
                        decode_tok_per_s=info.get('tokens_per_second', 0))
        E.last = {'prompt_tokens': len(ids), 'completion_tokens': n, **info}; print(time.strftime('%H:%M:%S'), json.dumps(E.last), flush=True)
        if wire:
            try:
                result = wire.finish(stream, out, P.calls, end, stop_sequence, usage)
            except (ValueError, RecursionError):
                return fail(ToolError('Spine rejected the tool call cluster'))
            if stream:
                self.wfile.write(result)
                self.wfile.flush()
            else:
                result['timings'] = info
                if q.get('return_token_ids'):
                    result['token_ids'] = made_ids
                self.reply(200, result, template_key=template_key)
            return
        if stream:
            # One SSE frame publishes all calls and the success marker atomically.
            delta = {'tool_calls': P.calls} if P.calls else {}
            if stream_options is None:
                chunk(delta, end, usage=usage, timings=info)
            else:
                chunk(delta, end, timings=info)
                if stream_options.get('include_usage'):
                    chunk(None, usage=usage)
            self.wfile.write(b'data: [DONE]\n\n')
            self.wfile.flush()
            return
        m = {'role': 'assistant', 'content': out['content'] or (None if P.calls else '')}
        if out['reasoning']: m['reasoning_content'] = out['reasoning']
        if P.calls: m['tool_calls'] = [{k: v for k, v in c.items() if k != 'index'} for c in P.calls]
        self.reply(200, {'id': i, 'object': 'chat.completion' if chat else 'text_completion', 'created': made, 'model': NAME, 'choices': [{'index': 0, **({'message': m} if chat else {'text': out['content']}), 'finish_reason': end}], 'usage': usage, 'timings': info, **({'token_ids': made_ids} if q.get('return_token_ids') else {})}, template_key=template_key)


class Server(ThreadingHTTPServer):
    daemon_threads = True; request_queue_size = 64


S = Server(('127.0.0.1', a.port), Handler); threading.Thread(target=S.serve_forever, daemon=True).start(); E.start()
for s in (signal.SIGINT, signal.SIGTERM): signal.signal(s, lambda *_: E.p.poll() is None and E.p.send_signal(signal.SIGINT))
while True:
    try: rc = E.p.wait(); break
    except KeyboardInterrupt: pass
E.gone.set(); print(f'engine ended with {rc}', flush=True); time.sleep(.3); sys.exit(rc)
