#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Local VegaJet router. Config: {"engines":{"qwen4":{"aliases":["q"]}}}.
Profiles: {"default_profile":"fast","profiles":{"fast":{"temperature":0.3}}}.
Flat maps also work. Explicit request parameters override profile defaults.
Command templates are argv strings (no shell); use {model} and {backend_port}.
HY41 profiles hy41-long-256k, hy41-long-512k and hy41-long-1m launch
--ctx C --chats 1 and require matching /health. Four active slots are not
supported by the serial adapter. Exact profiles are greedy and uncapped.
"""
import argparse
from contextlib import contextmanager
import http.client as http
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import select
import shlex
import signal
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOOPBACK = '127.0.0.1'
ALIASES = {'qwen4-35b-a3b': 'qwen4', 'mistral-5-nano': 'mistral-nano',
           'hy41-flash': 'hy41', 'hy4.1-flash': 'hy41', 'ds41': 'deepseek'}
HY_NATIVE = 1048576
# Verified contiguous bytes and special IDs in the HY41 tokenizer.
HY_VOCAB = 120832
# Long, non-streaming prefill can be silent for over an hour. This is only
# an HTTP read timeout. The card lease and launcher time limits still apply.
HY_RESPONSE_TIMEOUT = 6 * 60 * 60
HY_LONG = {'hy41-long-256k': 262144, 'hy41-long-512k': 524288, 'hy41-long-1m': HY_NATIVE}
HY_CAPACITY = {'ctx', 'chats', 'active_slots', 'ctx_per_slot', 'slots', 'park_gb', 'turbo',
               'context', 'context_length', 'max_model_len'}


def resolve(model, profile, params, data):
    """Keep launch settings out of HY chat JSON and bind them to the lease."""
    options = dict(params)
    require(options.pop('engine', model) == model, 'profile is for a different engine')
    if model != 'hy41':
        require(not (profile or '').startswith('hy41-'), 'HY41 profile requires hy41')
        return None, {**options, **data}
    exact = profile in HY_LONG or profile == 'long-1m'
    require(not HY_CAPACITY.intersection(data), 'select capacity with vegajet_profile')
    has_ctx = 'ctx' in options
    ctx = options.pop('ctx', None)
    chats = options.pop('chats', 1)
    require(type(chats) is int and chats == 1, 'HY41 supports one active slot only')
    require(options.pop('turbo', False) is False and options.pop('park_gb', 0) == 0
            and not HY_CAPACITY.intersection(options), 'unsupported HY41 capacity setting')
    if has_ctx:
        require(type(ctx) is int and 262144 <= ctx <= HY_NATIVE and ctx % 128 == 0, 'invalid HY41 context')
    if exact:
        require(ctx == HY_LONG.get(profile, HY_NATIVE), 'incorrect long profile context')
        # Let the backend interpret nested template/effort settings exactly as
        # it would on the direct path; a profile-level 'high' masks no_think.
        options.pop('reasoning_effort', None)
        options.pop('max_thinking_tokens', None)
        options.update(temperature=0, top_p=1, min_p=0)
        for key in ('temperature', 'top_p', 'min_p'):
            if key in data:
                require(type(data[key]) in (int, float) and data[key] == options[key],
                        'long profile requires greedy sampling')
        caps = {'max_thinking_tokens', 'thinking_budget', 'reasoning_budget', 'budget_tokens'}
        merged = {**options, **data}
        for settings in (merged, merged.get('thinking'), merged.get('chat_template_kwargs')):
            if isinstance(settings, dict):
                require(not caps.intersection(settings), 'long profile does not allow reasoning caps')
    # A request without a profile still requires the native HY capacity.
    return (HY_NATIVE if ctx is None else ctx), {**options, **data}


clock = time.monotonic


def require(condition, message):
    if not condition:
        raise ValueError(message)


def strict_request(raw, *, exact_numbers=False):
    def pairs(items):
        obj = dict(items)
        require(len(obj) == len(items), 'duplicate JSON key')
        return obj

    def finite(text):
        value = float(text)
        require(math.isfinite(value), 'nonfinite JSON value')
        if exact_numbers:
            # The attached HY server receives a re-encoded object. Do not lose
            # a fraction or silently underflow before its schema validator runs.
            from decimal import Decimal, InvalidOperation
            try:
                require(Decimal(text) == Decimal(repr(value)), 'lossy JSON number')
            except InvalidOperation as exc:
                raise ValueError('invalid JSON exponent') from exc
        return value

    return json.loads(raw, object_pairs_hook=pairs, parse_float=finite, parse_constant=finite)


def read_json(path):
    data = strict_request(path.read_bytes())
    require(isinstance(data, dict), 'expected a JSON object')
    return data


class Attachment:
    """Bind to an existing sealed HY session. The card.sh client owns its lifetime."""
    def __init__(self, args):
        self.ctx = args.attach_hy41_context
        self.weights = args.attach_hy41_weights
        require(self.ctx in HY_LONG.values() and self.weights in ('stock', 'uncensored')
                and args.attach_hy41_ready, 'all three HY41 attachment options are required')
        require(not args.cooldown_cmd and not args.idle_timeout,
                'attached HY41 servers are managed by the lease holder')
        receipt = read_json(args.attach_hy41_ready)
        launch = receipt['launch']
        command = launch['command']
        require(re.fullmatch('[a-f0-9]{32}', launch['job']) and
                re.fullmatch('[a-f0-9]{64}', launch['host']) and
                isinstance(command, list) and all(isinstance(s, str) for s in command)
                and command[3:5] == ['serve', 'hy41'] and Path(command[2]).name == 'vegajet-run',
                'expected the HY41 live launcher receipt')
        for flag, value in (('--port', args.backend_port), ('--ctx', self.ctx)):
            require(command.count(flag) == 1 and command[command.index(flag)+1] == str(value),
                    'HY41 attachment target differs from the lease')
        require(command.count('--stock') == int(self.weights == 'stock')
                and not any(arg.startswith(('--stock=', '--port=', '--ctx=')) for arg in command),
                'ambiguous attachment or wrong attached weights')
        cards = launch['initial']['cards']
        require(isinstance(cards, list) and len(cards) == 3 and
                len({c['uid'] for c in cards}) == 3 and
                all(re.fullmatch('[a-f0-9]{16}', c['uid']) and type(c['watts']) in (int, float)
                    and 0 < c['watts'] <= 200 and type(c['mem_mC']) is type(c['junction_mC']) is int
                    and 0 < c['mem_mC'] < 72000 and 0 < c['junction_mC'] < 81000
                    and all(type(c['errors'][block][key]) is int and c['errors'][block][key] == 0
                            for block in ('umc', 'gfx', 'sdma', 'mmhub')
                            for key in ('ue', 'de') if key == 'ue' or block == 'umc'
                            or key in c['errors'][block]) for c in cards),
                'unhealthy TP3 launcher receipt')
        self.boot = self.inspect(receipt['health'], initial=True)

    def inspect(self, health, initial=False):
        require(health['status'] == 'ok' and health['model'] == 'hy4.1-flash'
                and type(health['context']) is int and health['context'] == self.ctx
                and health['weights'] == self.weights
                and all(type(health[k]) is int and health[k] == v
                        for k, v in (('active_slots', 1), ('parked_slots', 0)))
                and type(health['up_seconds']) is int and health['up_seconds'] >= 0,
                'different attached HY41 instance')
        frame = health['temperature']
        require(isinstance(frame, list) and len(frame) == 5 and all(type(x) is int for x in frame)
                and 0 < frame[0] < 72 and 0 < frame[1] < 81 and 0 < frame[2] < 126
                and frame[3] == 0 and 0 < frame[4] <= time.monotonic_ns(), 'unsafe HY41 telemetry')
        boot = frame[4] - health['up_seconds'] * 1_000_000_000
        if not initial:
            observed = time.monotonic_ns()
            require(observed - frame[4] <= 750_000_000
                    and abs(boot - self.boot) < 2_000_000_000, 'stale or restarted HY41 instance')
            # One locked dispatch, one numeric record. Never retain a prompt,
            # query string, address or credential in the attachment log.
            receipt = ('HY41_ROUTER ' + ' '.join(map(str, (observed, *frame))) + '\n').encode('ascii')
            require(os.write(2, receipt) == len(receipt), 'incomplete attached admission receipt')
        return boot


def routes(path):
    config = read_json(path)
    engines = config.get('engines', config.get('models', config))
    require(isinstance(engines, (dict, list)) and engines, 'expected nonempty engines')
    models, lookup = [], {}
    entries = engines.items() if isinstance(engines, dict) else ((None, x) for x in engines)
    for name, spec in entries:
        if name is None and isinstance(spec, str):
            name, spec = spec, {}
        require(isinstance(spec, dict), 'expected engine object')
        if name is None:
            name = spec.get('id', spec.get('name', spec.get('model')))
        aliases = spec.get('aliases', [])
        require(isinstance(aliases, list), 'aliases must be a list')
        if 'model_id' in spec:
            aliases = [*aliases, spec['model_id']]
        for key in [name, *aliases]:
            require(isinstance(key, str) and key.strip() and not key.startswith('-'), 'invalid model name')
            require(key not in lookup or lookup[key] == name, 'ambiguous model alias')
            lookup[key] = name
        require(name not in models, 'duplicate model')
        models.append(name)
    for alias, name in ALIASES.items():
        if name in models:
            lookup.setdefault(alias, name)
    return models, lookup


class Profiles:
    def __init__(self, path, selected):
        self.path = path or Path('vegajet_profiles.json')
        self.optional = path is None
        self.selected = selected
        self.lock = threading.Lock()
        self.stamp = None
        self.table, self.default = {}, None
        self.load()

    def load(self):
        with self.lock:
            try:
                stat = self.path.stat()
            except FileNotFoundError:
                if not self.optional or self.selected or self.stamp is not None:
                    raise
                return {}, None
            stamp = (stat.st_mtime_ns, stat.st_ino, stat.st_size)
            if stamp != self.stamp:
                doc = read_json(self.path)
                table = doc.get('profiles', doc)
                require(isinstance(table, dict), 'expected profiles map')
                default = self.selected
                if 'profiles' in doc and default is None:
                    default = doc.get('default_profile', doc.get('default'))
                if default is None and 'default' in table:
                    default = 'default'
                for name, params in table.items():
                    require(name and isinstance(params, dict), 'invalid profile')
                    if name in HY_LONG:
                        resolve('hy41', name, params, {})
                    require(not {'model', 'vegajet_profile'} & params.keys(), 'profile cannot change routing')
                require(default is None or isinstance(default, str) and default in table, 'unknown default profile')
                self.table, self.default, self.stamp = table, default, stamp
            return self.table, self.default


def terminate(proc, timeout):
    # Launchers may spawn workers. Reap the leader and stop the whole session's group.
    for sig, grace in ((signal.SIGINT, timeout), (signal.SIGTERM, 2), (signal.SIGKILL, 2)):
        try:
            os.killpg(proc.pid, sig)
            end = clock() + grace
            while clock() < end:
                proc.poll()
                os.killpg(proc.pid, 0)
                time.sleep(0.025)
        except ProcessLookupError:
            break
    proc.wait(timeout=2)


class Router:
    def __init__(self, args):
        self.args = args
        self.models, self.lookup = routes(args.config)
        self.attachment = None
        if any(getattr(args, 'attach_hy41_' + key, None) is not None
               for key in ('context', 'weights', 'ready')):
            self.attachment = Attachment(args)
            require('hy41' in self.models, 'attachment requires HY41')
            self.models = ['hy41']
            self.lookup = {k: v for k, v in self.lookup.items() if v == 'hy41'}
        self.profiles = Profiles(args.profiles, args.profile)
        require(self.profiles.selected not in HY_LONG or 'hy41' in self.models, 'HY41 profile requires hy41')
        self.template = shlex.split(args.backend_cmd_template)
        require(self.template, 'empty backend command')
        self.commands = {name: [part.format(model=name, backend_port=args.backend_port,
                                            port=args.backend_port) for part in self.template]
                         for name in self.models}
        self.cooldown = shlex.split(args.cooldown_cmd or '')
        self.started = self.last_use = clock()
        self.closing = threading.Event()
        # Hold the lease through the last response byte, including streamed events.
        self.lease = threading.Lock()
        self.state = threading.Lock()
        self.proc = self.active = self.context = None
        self.switches = 0
        self.waiting = 0

    def status(self):
        table, default = self.profiles.load()
        with self.state:
            return dict(active_model=self.active, backend_port=self.args.backend_port,
                        attached_hy41_context=self.attachment.ctx if self.attachment else None,
                        uptime_s=round(clock() - self.started, 3), switch_count=self.switches,
                        profile=default, profiles_available=sorted(table),
                        hy41_long_profiles={k: v for k, v in HY_LONG.items() if k in table and 'hy41' in self.models},
                        active_context=self.context, waiting_requests=self.waiting,
                        requested_active_slots=1 if self.context is not None else None,
                        active_slots=1 if self.active == 'hy41' and self.context is not None else None)

    def stop(self):
        with self.state:
            self.active = self.context = None
        if self.proc is not None:
            terminate(self.proc, self.args.stop_timeout)
            self.proc = None

    def shutdown(self):
        self.closing.set()
        if self.attachment:
            with self.state:
                self.active = self.context = None
            return
        while not self.lease.acquire(timeout=.25):
            # A client may stop reading indefinitely. Once a backend is active,
            # no lifecycle transition can start after closing, so stop it here
            # without waiting for that client's daemon thread to finish.
            with self.state:
                if self.active is None:
                    continue
                proc = self.proc
                self.active = self.context = self.proc = None
            terminate(proc, self.args.stop_timeout)
            return
        try:
            self.stop()
        finally:
            self.lease.release()

    def maintain(self):
        if self.lease.acquire(False):
            try:
                idle = self.args.idle_timeout
                if self.proc and (self.proc.poll() is not None or (idle and clock()-self.last_use >= idle)):
                    self.stop()
            finally:
                self.lease.release()

    def ready(self, end, model, ctx):
        # HY41 lists the model even while it is loading.
        for path in (('/health',) if model == 'hy41' else ('/v1/models', '/health')):
            if self.closing.is_set() or clock() >= end:
                return False
            conn = http.HTTPConnection(LOOPBACK, self.args.backend_port, timeout=min(1, end-clock()))
            try:
                conn.request('GET', path)
                with conn.getresponse() as response:
                    if 200 <= response.status < 300:
                        if model == 'hy41':
                            raw = response.read(65537)
                            require(len(raw) <= 65536, 'oversize backend health')
                            health = strict_request(raw)
                            if self.attachment:
                                self.attachment.inspect(health)
                            if not (isinstance(health, dict) and health.get('status') == 'ok'
                                    and health.get('model') in ('hy41', 'hy41-flash', 'hy4.1-flash')
                                    and type(health.get('context')) is int and health['context'] == ctx
                                    and type(health.get('active_slots')) is int
                                    and health['active_slots'] == 1):
                                raise RuntimeError('HY41 backend capacity mismatch')
                        return True
            except (ValueError, RecursionError, KeyError, TypeError) as exc:
                raise RuntimeError('invalid backend health') from exc
            except (OSError, http.HTTPException):
                pass
            finally:
                conn.close()
        return False

    def activate(self, model, ctx=None, check_client=lambda: None):
        check_client()
        if model == 'hy41' and ctx is None:
            ctx = HY_NATIVE
        if self.attachment:
            # There is no launch or teardown path for an attached process.
            if model != 'hy41' or ctx != self.attachment.ctx:
                raise RuntimeError('cannot switch the attached HY41 backend')
            with self.state:
                self.active = self.context = None
            if not self.ready(clock() + 1, model, ctx):
                raise RuntimeError('attached HY41 server unavailable')
            check_client()
            with self.state:
                if self.closing.is_set():
                    raise RuntimeError('router closing')
                self.active, self.context = model, ctx
            return
        with self.state:
            if self.closing.is_set():
                raise RuntimeError('router closing')
            if self.active == model and self.context == ctx and self.proc.poll() is None:
                return
            self.active = self.context = None
        if self.proc:
            self.stop()
            if self.cooldown:
                hook = subprocess.Popen(self.cooldown, start_new_session=True)
                try:
                    while hook.poll() is None:
                        if self.closing.wait(.1):
                            raise RuntimeError('router closing')
                    if hook.returncode:
                        raise RuntimeError('cooldown failed')
                finally:
                    if hook.poll() is None:
                        terminate(hook, self.args.stop_timeout)
        # Always finish a required cooldown, even if its requester left.
        check_client()
        # Never mistake an unrelated listener for a successful startup.
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((LOOPBACK, self.args.backend_port))
        if self.closing.is_set():
            raise RuntimeError('router closing')
        command = self.commands[model]
        if ctx is not None:
            command = [*command, '--ctx', str(ctx), '--chats', '1']
        self.proc = subprocess.Popen(command, start_new_session=True)
        end = clock() + self.args.start_timeout
        try:
            while not self.closing.is_set() and clock() < end:
                check_client()
                if self.proc.poll() is not None:
                    raise RuntimeError('backend exited')
                if self.ready(end, model, ctx) and self.proc.poll() is None:
                    check_client()
                    with self.state:
                        if self.closing.is_set():
                            raise RuntimeError('router closing')
                        self.active, self.context = model, ctx
                        self.switches += 1
                    return
                self.closing.wait(.05)
            raise TimeoutError('backend not ready')
        except Exception:
            self.stop()
            raise


HOP = {'connection', 'keep-alive', 'proxy-authenticate', 'proxy-authorization',
       'te', 'trailer', 'transfer-encoding', 'upgrade', 'proxy-connection'}


def headers(message, exclude):
    skip = HOP | exclude | {x.strip().lower() for x in message.get('Connection', '').split(',')}
    return [(k, v) for k, v in message.items() if k.lower() not in skip]


class ClientGone(ConnectionError):
    pass


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *values):
        if getattr(getattr(self.server, 'router', None), 'attachment', None) is None:
            super().log_message(fmt, *values)

    def setup(self):
        super().setup()
        self.peer = select.poll()
        self.peer.register(self.connection, select.POLLERR | select.POLLHUP | select.POLLRDHUP)

    def disconnected(self):
        return bool(self.peer.poll(0))

    def check_client(self):
        if self.disconnected():
            raise ClientGone()

    @contextmanager
    def interrupt_on_disconnect(self, upstream):
        # getresponse() and chunked read1() can both block for hours between
        # model events. A separate fd remains valid after http.client hands the
        # connection to a close-delimited response. Never replay a POST.
        done = threading.Event()
        with upstream.dup() as interrupt:
            def watch():
                while not done.wait(.05):
                    if self.disconnected():
                        try:
                            interrupt.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                        return
            watcher = threading.Thread(target=watch, daemon=True)
            watcher.start()
            try:
                yield
            finally:
                done.set()
                watcher.join()

    # HTTP/1.0 close framing also handles dechunked, unbounded SSE responses.
    def reply(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def error(self, code, message):
        if self.path.partition('?')[0] == '/v1/messages':
            kind = {404: 'not_found_error', 503: 'overloaded_error'}.get(
                code, 'invalid_request_error' if code < 500 else 'api_error')
            return self.reply(code, {'type': 'error', 'error': {'type': kind, 'message': message}})
        self.reply(code, {'error': {'message': message}})

    def do_GET(self):
        router = self.server.router
        path = self.path.partition('?')[0]
        if path == '/v1/models':
            with router.state:
                active = router.active
            self.reply(200, dict(object='list', active_model=active,
                                 data=[dict(id=m, object='model', owned_by='vegajet') for m in router.models]))
        elif path == '/v1/status':
            try:
                status = router.status()
            except (OSError, ValueError):
                return self.error(503, 'invalid profile configuration')
            self.reply(200, status)
        else:
            self.error(404, 'unknown endpoint')

    def do_POST(self):
        router = self.server.router
        path = self.path.partition('?')[0]
        # A raw completion can carry exact token IDs. Only the leased, fixed
        # HY41 attachment has a verified tokenizer and context for that input.
        raw_completion = path == '/v1/completions'
        if raw_completion:
            if router.attachment is None:
                return self.error(404, 'unknown endpoint')
        elif path not in ('/v1/chat/completions', '/v1/messages'):
            return self.error(404, 'unknown endpoint')
        try:
            require(len(self.headers.get_all('Content-Length', [])) == 1, 'ambiguous length')
            require(len(self.headers.get_all('X-VJ-Template-Key', [])) <= 1, 'ambiguous template key')
            length = self.headers['Content-Length'].strip()
            require(length.isascii() and length.isdecimal() and len(length) <= 20
                    and 'Transfer-Encoding' not in self.headers, 'invalid length')
            size = int(length)
            if size > 64 * 1024 * 1024:
                return self.error(413, 'request too large')
            raw = self.rfile.read(size)
            require(len(raw) == size, 'incomplete request')
            data = strict_request(raw, exact_numbers=router.attachment is not None)
            require(isinstance(data, dict) and isinstance(data.get('model'), str), 'missing model')
        except (ValueError, RecursionError):
            return self.error(400, 'expected JSON with model and Content-Length')
        model = router.lookup.get(data['model'])
        if not model or (raw_completion and model != 'hy41'):
            return self.error(404, 'unknown model')
        try:
            table, default = router.profiles.load()
        except (OSError, ValueError):
            return self.error(503, 'invalid profile configuration')
        if 'vegajet_profile' in data and not isinstance(data['vegajet_profile'], str):
            return self.error(400, 'invalid profile')
        profile = data.pop('vegajet_profile', default)
        if profile is not None and profile not in table:
            return self.error(400, 'unknown profile')
        data['model'] = model
        params = table.get(profile, {})
        try:
            ctx, payload = resolve(model, profile, params, data)
            if router.attachment:
                require(ctx == router.attachment.ctx, 'profile differs from the attached context')
            if raw_completion:
                prompt = data.get('prompt')
                require(bool(prompt) and (isinstance(prompt, str) or
                        isinstance(prompt, list) and len(prompt) < ctx
                        and all(type(t) is int and 0 <= t < HY_VOCAB for t in prompt)),
                        'expected raw prompt text or token IDs')
                require(payload['prompt'] is prompt and not {'messages', 'tools', 'reasoning_history'}.intersection(payload)
                        and not payload.get('template_cache') and not payload.get('tool_retries')
                        and 'X-VJ-Template-Key' not in self.headers,
                        'ambiguous raw completion')
                if isinstance(prompt, list):
                    budget = payload.get('max_completion_tokens', payload.get('max_tokens', 1))
                    require(type(budget) is int and 0 < budget <= ctx-len(prompt), 'invalid raw output budget')
            body = json.dumps(payload, allow_nan=False).encode()
        except (ValueError, RecursionError) as exc:
            return self.error(400, str(exc))
        queued = clock()
        with router.state:
            router.waiting += 1
        try:
            while not router.lease.acquire(timeout=.05):
                if self.disconnected():
                    return
                if router.closing.is_set():
                    return self.error(502, 'router closing')
        finally:
            with router.state:
                router.waiting -= 1
        try:
            self.queue_ms = (clock() - queued) * 1000
            router.activate(model, ctx, self.check_client)
            self.check_client()
            self.proxy(router.args.backend_port, body, model)
        except ClientGone:
            return
        except (OSError, RuntimeError, subprocess.SubprocessError, http.HTTPException):
            if not getattr(self, 'responding', False) and not self.disconnected():
                self.error(502, 'backend unavailable')
        finally:
            router.last_use = clock()
            router.lease.release()

    def proxy(self, port, body, model):
        timeout = HY_RESPONSE_TIMEOUT if model == 'hy41' else 600
        # Only model execution can justify a long wait. Bound the time before
        # we have a connected socket that the disconnect watcher can stop.
        conn = http.HTTPConnection(LOOPBACK, port, timeout=2)
        try:
            private = {'x-vj-template-key'} if model != 'hy41' else set()
            outgoing = dict(headers(self.headers, {'host', 'content-length', 'expect'} | private))
            conn.connect()
            self.check_client()
            conn.sock.settimeout(timeout)
            with self.interrupt_on_disconnect(conn.sock):
                conn.request('POST', self.path, body, outgoing)
                with conn.getresponse() as response:
                    self.responding = True
                    self.send_response(response.status)
                    self.send_header('X-VJ-Router-Queue-Ms', f'{self.queue_ms:.3f}')
                    skip = {'server', 'date', 'x-vj-router-queue-ms'} | private
                    if response.chunked:
                        skip.add('content-length')
                    for key, value in headers(response.headers, skip):
                        self.send_header(key, value)
                    self.end_headers()
                    while True:
                        chunk = response.read1(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
        finally:
            conn.close()


class RouterServer(ThreadingHTTPServer):
    # Match the HY adapter backlog for simultaneous client arrivals.
    request_queue_size = 64


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default=LOOPBACK)
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--backend-port', type=int, default=8081)
    parser.add_argument('--attach-hy41-context', type=int, choices=tuple(HY_LONG.values()))
    parser.add_argument('--attach-hy41-weights', choices=('stock', 'uncensored'))
    parser.add_argument('--attach-hy41-ready', type=Path, help='sealed campaign live.py ready.json')
    parser.add_argument('--config', type=Path, default=Path('engines/engines.json'))
    parser.add_argument('--profiles', type=Path)
    parser.add_argument('--profile')
    runner = Path(__file__).resolve().parents[1] / 'vegajet-run'
    parser.add_argument('--backend-cmd-template', default=shlex.join([str(runner), 'serve', '{model}', '--port', '{backend_port}']))
    parser.add_argument('--cooldown-cmd')
    parser.add_argument('--stop-timeout', type=float, default=20)
    parser.add_argument('--start-timeout', type=float, default=180)
    parser.add_argument('--idle-timeout', type=float, default=0)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    try:
        require(args.host == 'localhost' or ipaddress.IPv4Address(args.host).is_loopback, 'loopback only')
        require(0 <= args.port <= 65535 and 0 < args.backend_port <= 65535 and
                args.port != args.backend_port, 'invalid or conflicting ports')
        require(all(math.isfinite(x) and x >= 0 for x in (args.start_timeout, args.stop_timeout,
                                                          args.idle_timeout)), 'invalid timeout')
        router = Router(args)
    except (OSError, ValueError, KeyError, IndexError, AttributeError, TypeError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps(dict(routes=router.lookup, **router.status()), indent=2))
        return
    with RouterServer((args.host, args.port), Handler) as server:
        server.router = router
        server.timeout = .1
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: router.closing.set())
        try:
            while not router.closing.is_set():
                server.handle_request()
                router.maintain()
        finally:
            router.shutdown()


if __name__ == '__main__':
    main()
