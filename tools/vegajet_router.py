#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Local VegaJet router. Config: {"engines":{"qwen4":{"aliases":["q"]}}}.
Profiles: {"default_profile":"fast","profiles":{"fast":{"temperature":0.3}}}.
Flat maps also work. Explicit request parameters override profile defaults.
Command templates are argv strings (no shell); use {model} and {backend_port}.
"""
import argparse
import http.client as http
import ipaddress
import json
import math
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOOPBACK = '127.0.0.1'
ALIASES = {'qwen4-35b-a3b': 'qwen4', 'mistral-5-nano': 'mistral-nano',
           'hy41-flash': 'hy41', 'ds41': 'deepseek'}
clock = time.monotonic


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    with path.open(encoding='utf-8') as f:
        data = json.load(f)
    require(isinstance(data, dict), 'expected a JSON object')
    return data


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
        self.profiles = Profiles(args.profiles, args.profile)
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
        self.proc = self.active = None
        self.switches = 0

    def status(self):
        table, default = self.profiles.load()
        with self.state:
            return dict(active_model=self.active, backend_port=self.args.backend_port,
                        uptime_s=round(clock() - self.started, 3), switch_count=self.switches,
                        profile=default, profiles_available=sorted(table))

    def stop(self):
        with self.state:
            self.active = None
        if self.proc is not None:
            terminate(self.proc, self.args.stop_timeout)
            self.proc = None

    def shutdown(self):
        self.closing.set()
        while not self.lease.acquire(timeout=.25):
            # A client may stop reading indefinitely. Once a backend is active,
            # no lifecycle transition can start after closing, so stop it here
            # without waiting for that client's daemon thread to finish.
            with self.state:
                if self.active is None:
                    continue
                proc = self.proc
                self.active = None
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

    def ready(self, end):
        for path in ('/v1/models', '/health'):
            if self.closing.is_set() or clock() >= end:
                return False
            conn = http.HTTPConnection(LOOPBACK, self.args.backend_port, timeout=min(1, end-clock()))
            try:
                conn.request('GET', path)
                with conn.getresponse() as response:
                    if 200 <= response.status < 300:
                        return True
            except (OSError, http.HTTPException):
                pass
            finally:
                conn.close()
        return False

    def activate(self, model):
        with self.state:
            if self.closing.is_set():
                raise RuntimeError('router closing')
            if self.active == model and self.proc.poll() is None:
                return
            self.active = None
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
        # Never mistake an unrelated listener for a successful startup.
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((LOOPBACK, self.args.backend_port))
        if self.closing.is_set():
            raise RuntimeError('router closing')
        self.proc = subprocess.Popen(self.commands[model], start_new_session=True)
        end = clock() + self.args.start_timeout
        try:
            while not self.closing.is_set() and clock() < end:
                if self.proc.poll() is not None:
                    raise RuntimeError('backend exited')
                if self.ready(end) and self.proc.poll() is None:
                    with self.state:
                        self.active = model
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


class Handler(BaseHTTPRequestHandler):
    # HTTP/1.0 close framing also handles dechunked, unbounded SSE responses.
    def reply(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def error(self, code, message):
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
        if self.path.partition('?')[0] not in ('/v1/chat/completions', '/v1/messages'):
            return self.error(404, 'unknown endpoint')
        router = self.server.router
        try:
            size = int(self.headers.get('Content-Length', '-1'))
            require(size >= 0 and 'Transfer-Encoding' not in self.headers, 'invalid length')
            if size > 64 * 1024 * 1024:
                return self.error(413, 'request too large')
            data = json.loads(self.rfile.read(size))
            require(isinstance(data, dict) and isinstance(data.get('model'), str), 'missing model')
        except (ValueError, RecursionError):
            return self.error(400, 'expected JSON with model and Content-Length')
        model = router.lookup.get(data['model'])
        if not model:
            return self.error(404, 'unknown model')
        try:
            table, default = router.profiles.load()
        except (OSError, ValueError):
            return self.error(503, 'invalid profile configuration')
        profile = data.pop('vegajet_profile', default)
        if profile is not None and (not isinstance(profile, str) or profile not in table):
            return self.error(400, 'unknown profile')
        data['model'] = model
        body = json.dumps({**table.get(profile, {}), **data}).encode()
        with router.lease:
            try:
                router.activate(model)
                self.proxy(router.args.backend_port, body)
            except (OSError, RuntimeError, subprocess.SubprocessError, http.HTTPException):
                if not getattr(self, 'responding', False):
                    self.error(502, 'backend unavailable')
            finally:
                router.last_use = clock()

    def proxy(self, port, body):
        conn = http.HTTPConnection(LOOPBACK, port, timeout=600)
        try:
            outgoing = dict(headers(self.headers, {'host', 'content-length', 'expect'}))
            conn.request('POST', self.path, body, outgoing)
            with conn.getresponse() as response:
                self.responding = True
                self.send_response(response.status)
                skip = {'server', 'date'}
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default=LOOPBACK)
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--backend-port', type=int, default=8081)
    parser.add_argument('--config', type=Path, default=Path('engines/engines.json'))
    parser.add_argument('--profiles', type=Path)
    parser.add_argument('--profile')
    parser.add_argument('--backend-cmd-template', default='vegajet-run serve {model} --port {backend_port}')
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
    except (OSError, ValueError, KeyError, IndexError, AttributeError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps(dict(routes=router.lookup, **router.status()), indent=2))
        return
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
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
