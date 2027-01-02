#!/usr/bin/env python3
"""Loopback OpenAI router; existing launchers retain GPU leases and safety checks."""
import fcntl
import http.client
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOME = Path.home()
RUN = HOME / 'local-ai/run'
ROUTES = {
    'deepseek-v4.1-flash-coder': ('strata-dsv41.service', 8081, 1048576),
    'flash-next-ud-iq3xxs': ('strata-flash-next.service', 8080, 262144),
    'flash-next-coder': ('strata-coder.service', 8080, 262208),
    'ornith-122b': ('ornith-server.service', 8090, 262144),
    'flint': ('flint-server.service', 8016, 262144),
    'flint-q8': ('flint-q8-window.service', 8018, 262144),
}


class RouterError(Exception):
    pass


def systemctl(*args):
    result = subprocess.run(['systemctl', '--user', *args], capture_output=True, text=True, timeout=90)
    if result.returncode:
        raise RouterError(f'systemctl {" ".join(args)} failed: {result.stderr.strip() or result.stdout.strip()}')
    return result.stdout.strip()


def get_json(port, path):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
    try:
        conn.request('GET', path)
        res = conn.getresponse()
        if res.status != 200:
            raise RouterError(f'backend {port}{path}: HTTP {res.status}')
        return json.loads(res.read())
    finally:
        conn.close()


def listening(port):
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(('127.0.0.1', port)) == 0


class Router:
    def __init__(self):
        # ponytail: one global request lock; these engines share the same two GPUs.
        self.lock = threading.Lock()

    def safety(self):
        for name in ('TRIPPED', 'NO-GPU-STOP'):
            if (RUN / name).exists():
                raise RouterError(f'GPU safety latch {name} present')
        for name in ('vifted', 'mi50-guard', 'mi50-vrmem1-watch'):
            result = subprocess.run(['systemctl', 'is-active', '--quiet', name], timeout=10)
            if result.returncode:
                raise RouterError(f'GPU safety service {name} inactive')
        try:
            if time.time() - (RUN / 'heartbeat').stat().st_mtime > 5:
                raise RouterError('GPU guard heartbeat stale')
            chips = [h for h in Path('/sys/class/hwmon').glob('hwmon*')
                     if (h / 'name').read_text().strip() == 'amdgpu' and (h / 'power1_cap').exists()]
            if len(chips) != 2 or any(int((h / 'power1_cap').read_text()) != 150000000 for h in chips):
                raise RouterError('Both MI50 power caps must be 150 W')
        except OSError as exc:
            raise RouterError('Cannot verify GPU safety telemetry') from exc

    def active(self):
        return {unit for unit, _, _ in ROUTES.values()
                if systemctl('show', unit, '-p', 'ActiveState', '--value') in ('active', 'activating', 'deactivating')}

    def identity(self, model):
        _, port, context = ROUTES[model]
        data = get_json(port, '/v1/models').get('data', [])
        row = next((row for row in data if row.get('id') == model and not row.get('alias_of')), None)
        if row is None:
            raise RouterError(f'Backend on {port} is not requested model {model}')
        reported = row.get('meta', {}).get('n_ctx')
        if reported is not None and int(reported) < context:
            raise RouterError(f'{model}: backend context {reported} below catalog {context}')
        if row.get('status', {}).get('value', 'loaded') != 'loaded':
            raise RouterError(f'{model} is not loaded')

    def idle(self, port):
        slots = get_json(port, '/slots')
        if not isinstance(slots, list) or not slots or any(s.get('is_processing') is not False for s in slots):
            raise RouterError(f'Backend on {port} is busy or cannot prove idle; retry after its request finishes')
        if port in (8080, 8081):
            activity = get_json(port, '/v1/status').get('activity', {})
            if activity.get('in_flight') != 0:
                raise RouterError(f'Backend on {port} has queued or running requests')

    def ensure(self, model):
        if model not in ROUTES:
            raise RouterError(f'Unknown local model: {model}')
        self.safety()
        unit, port, _ = ROUTES[model]
        active = self.active()
        # Never adopt a listener that is not owned by a known active unit.
        for other_port in {r[1] for r in ROUTES.values()}:
            if listening(other_port) and not any(u in active and p == other_port for u, p, _ in ROUTES.values()):
                raise RouterError(f'Unmanaged listener on {other_port}; refusing engine switch')
        if active == {unit} and listening(port):
            self.identity(model)
            return port
        for old in active:
            old_port = next(p for u, p, _ in ROUTES.values() if u == old)
            if not listening(old_port):
                raise RouterError(f'{old} is starting or stopping; retry when ready')
            self.idle(old_port)
        for old in active:
            logging.info('Stopping %s for %s', old, model)
            systemctl('stop', old)
        # Launchers acquire gpu.lock themselves; prove it is free after cleanup first.
        # A just-stopped unit's gpuq may need a moment to release the lock: wait briefly.
        wait_until = time.monotonic() + 15
        while True:
            try:
                with (RUN / 'gpu.lock').open('a') as lease:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= wait_until:
                    raise RouterError('GPU lease held by another owner; refusing start')
                threading.Event().wait(1)
        self.safety()
        logging.info('Starting %s for %s', unit, model)
        systemctl('start', unit)
        deadline = time.monotonic() + 1800
        last = 'backend not listening'
        try:
            while time.monotonic() < deadline:
                self.safety()
                state = systemctl('show', unit, '-p', 'ActiveState', '--value')
                if state not in ('active', 'activating'):
                    raise RouterError(f'{unit} {state}; inspect journalctl --user -u {unit}')
                try:
                    self.identity(model)
                    logging.info('Ready: %s on %s', model, port)
                    return port
                except (OSError, ValueError, RouterError) as exc:
                    last = str(exc)
                # Bounded backend readiness wait, not asynchronous job polling.
                threading.Event().wait(1)
            raise RouterError(f'Timed out loading {model}: {last}')
        except Exception:
            systemctl('stop', unit)
            raise


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        logging.info(fmt, *args)

    def reply(self, status, value):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def do_GET(self):
        if self.path == '/health':
            return self.reply(200, {'status': 'ok'})
        if self.path == '/v1/models':
            return self.reply(200, {'object': 'list', 'data': [
                {'id': model, 'object': 'model', 'meta': {'n_ctx': context}}
                for model, (_, _, context) in ROUTES.items()]})
        self.reply(404, {'error': {'message': 'Not found'}})

    def do_POST(self):
        if self.path not in ('/prepare', '/v1/chat/completions', '/v1/responses', '/v1/messages'):
            return self.reply(404, {'error': {'message': 'Unsupported local router endpoint'}})
        # This service is loopback-only and does not accept browser-origin requests.
        if self.headers.get('Origin') or self.headers.get('Transfer-Encoding'):
            return self.reply(403, {'error': {'message': 'Browser/chunked requests are not accepted'}})
        sent = False
        conn = None
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 32 * 1024 * 1024:
                raise ValueError('Expected JSON body up to 32 MiB')
            body = self.rfile.read(length)
            req = json.loads(body)
            if not isinstance(req, dict):
                raise ValueError('Expected a JSON object')
            model = req.get('model')
            if not isinstance(model, str):
                raise ValueError('Expected a string model ID')
            if model not in ROUTES:
                return self.reply(400, {'error': {'message': f'Unknown local model: {model}'}})
            # Hold through EOF (including on disconnect); never stop a live stream to switch models.
            with self.server.router.lock:
                port = self.server.router.ensure(model)
                if self.path == '/prepare':
                    return self.reply(200, {'model': model, 'ready': True})
                conn = http.client.HTTPConnection('127.0.0.1', port, timeout=1800)
                headers = {'Content-Type': 'application/json'}
                conn.request('POST', self.path, body=body, headers=headers)
                response = conn.getresponse()
                self.send_response(response.status)
                self.send_header('Content-Type', response.getheader('Content-Type', 'application/json'))
                self.send_header('Connection', 'close')
                self.send_header('Cache-Control', 'no-cache')
                self.end_headers()
                sent = True
                self.close_connection = True
                disconnected = False
                while chunk := response.read1(65536):
                    if not disconnected:
                        try:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            # Drain the bounded generation; /slots also gates the next switch.
                            disconnected = True
                conn.close()
        except (RouterError, OSError, ValueError, http.client.HTTPException, subprocess.SubprocessError) as exc:
            logging.error('Local router request failed: %s', exc)
            if not sent:
                self.reply(503, {'error': {'message': str(exc), 'type': 'local_router_error'}})
        finally:
            if conn:
                conn.close()


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    RUN.mkdir(exist_ok=True)
    with (RUN / 'router.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        server = ThreadingHTTPServer(('127.0.0.1', 8099), Handler)
        server.router = Router()
        server.serve_forever()


if __name__ == '__main__':
    main()
