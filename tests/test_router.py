# SPDX-License-Identifier: AGPL-3.0-only
import concurrent.futures
import http.client
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import tempfile
import time

import pytest

ROUTER = Path(__file__).resolve().parent.parent / 'tools' / 'vegajet_router.py'
CHAT = '/v1/chat/completions'
FAKE = r'''
import json, os, signal, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
model, port, *flags = sys.argv[1:]
class Backend(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == ('/health' if model == 'hy41' else '/v1/models') else 404)
        self.end_headers()
        if model == 'hy41':
            self.wfile.write(json.dumps(dict(status='ok', model=model, context=int(flags[flags.index('--ctx') + 1]),
                                             active_slots=int(flags[flags.index('--chats') + 1]))).encode())
    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.send_response(200)
        if data.get('stream'):
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Transfer-Encoding', 'chunked')
            self.end_headers()
            def emit(body):
                self.wfile.write(b'%x\r\n' % len(body) + body + b'\r\n')
            emit(b'data: first\n\n')
            for i in range(500):
                if Path('release').exists():
                    break
                time.sleep(.01)
            emit(b'data: [DONE]\n\n')
            emit(b'')
        else:
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(dict(pid=os.getpid(), engine=model, data=data, path=self.path,
                                            version=self.headers.get('anthropic-version'))).encode())
def stop(*_):
    Path(str(os.getpid()) + '.clean').touch()
    sys.exit(0)
signal.signal(signal.SIGINT, stop)
with HTTPServer(('127.0.0.1', int(port)), Backend) as server:
    server.serve_forever()
'''


def wait_for(predicate, timeout=5):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(.025)
    pytest.fail('condition not met before deadline')


class Client:
    def __init__(self, path):
        self.path = path
        self.profiles = path / 'profiles.json'
        self.profiles.write_text(json.dumps({'profiles': {'fast': {'temperature': .1, 'max_tokens': 8}},
                                             'default_profile': 'fast'}))
        (path / 'engines.json').write_text(json.dumps({'engines': {'qwen4': {}, 'hy41': {}}}))
        (path / 'fake.py').write_text(FAKE)
        with socket.socket() as a, socket.socket() as b:
            for sock in (a, b):
                sock.bind(('127.0.0.1', 0))
            self.port, self.backend = a.getsockname()[1], b.getsockname()[1]
        self.cmd = [sys.executable, str(ROUTER), '--config', 'engines.json', '--profiles', 'profiles.json',
                    '--port', str(self.port), '--backend-port', str(self.backend), '--stop-timeout', '1',
                    '--start-timeout', '3', '--backend-cmd-template',
                    shlex.join([sys.executable, 'fake.py', '{model}', '{backend_port}'])]

    def connect(self):
        return http.client.HTTPConnection('127.0.0.1', self.port, timeout=4)

    def call(self, path, data=None, code=200):
        conn = self.connect()
        try:
            if data is None:
                conn.request('GET', path)
            else:
                conn.request('POST', path, json.dumps(data), {'anthropic-version': 'test'})
            with conn.getresponse() as response:
                result = json.load(response)
                assert response.status == code, result
                return result
        finally:
            conn.close()

    def status(self):
        return self.call('/v1/status')

    def exited(self, pid):
        assert (self.path / f'{pid}.clean').exists()
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


@pytest.fixture
def client():
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
        yield Client(Path(folder))


@pytest.fixture
def live(client, request):
    args = getattr(request, 'param', [])
    proc = subprocess.Popen(client.cmd + args, cwd=client.path)
    def ready():
        assert proc.poll() is None
        try:
            return client.status()
        except ConnectionRefusedError:
            return False
    try:
        wait_for(ready)
        client.process = proc
        yield client
    finally:
        if proc.poll() is None:
            proc.terminate()
        assert proc.wait(timeout=6) == 0


def test_discovery_and_invalid_requests(live):
    models = live.call('/v1/models')
    assert [m['id'] for m in models['data']] == ['qwen4', 'hy41']
    assert models['active_model'] is None
    status = live.status()
    assert status['active_model'] is None and status['backend_port'] == live.backend
    assert status['profile'] == 'fast' and status['profiles_available'] == ['fast']
    assert status['uptime_s'] >= 0
    live.call(CHAT, {'model': 'unknown'}, 404)
    live.call(CHAT, {'model': 'qwen4', 'vegajet_profile': 'unknown'}, 400)
    live.call(CHAT, {}, 400)
    assert live.status()['switch_count'] == 0


def test_live_switch_and_shutdown(live):
    first = live.call(CHAT, {'model': 'qwen4-35b-a3b', 'messages': []})
    assert first['engine'] == first['data']['model'] == 'qwen4'
    assert first['data']['messages'] == []
    assert live.call('/v1/models')['active_model'] == 'qwen4'
    count = live.status()['switch_count']
    assert live.call(CHAT, {'model': 'qwen4'})['pid'] == first['pid']
    second = live.call('/v1/messages', {'model': 'hy41-flash'})
    assert second['path'] == '/v1/messages' and second['version'] == 'test'
    assert second['engine'] == second['data']['model'] == 'hy41'
    assert second['pid'] != first['pid']
    live.exited(first['pid'])
    status = live.status()
    assert status['switch_count'] == count + 1 and status['active_model'] == 'hy41'
    live.process.terminate()
    assert live.process.wait(timeout=4) == 0
    live.exited(second['pid'])


def test_profile_reload_and_precedence(live):
    first = live.call(CHAT, {'model': 'qwen4'})
    assert first['data']['temperature'] == .1
    stamp = live.profiles.stat().st_mtime_ns + 2_000_000_000
    live.profiles.write_text(json.dumps({'profiles': {'fast': {'temperature': .8},
                                                     'other': {'max_tokens': 27, 'temperature': .3}},
                                         'default': 'fast'}))
    os.utime(live.profiles, ns=(stamp, stamp))
    assert live.call(CHAT, {'model': 'qwen4'})['data']['temperature'] == .8
    other = live.call(CHAT, {'model': 'qwen4', 'vegajet_profile': 'other', 'temperature': 0})
    assert other['data'] == {'model': 'qwen4', 'max_tokens': 27, 'temperature': 0}
    assert other['pid'] == first['pid']
    assert live.status()['profiles_available'] == ['fast', 'other']


def test_stream_blocks_switch_not_status(live):
    conn = live.connect()
    try:
        conn.request('POST', CHAT, json.dumps({'model': 'qwen4', 'stream': True}))
        with conn.getresponse() as response, concurrent.futures.ThreadPoolExecutor(1) as pool:
            assert response.getheader('Content-Type') == 'text/event-stream'
            assert response.readline() == b'data: first\n'
            pending = pool.submit(live.call, CHAT, {'model': 'hy41'})
            try:
                time.sleep(.15)
                assert not pending.done() and live.status()['active_model'] == 'qwen4'
            finally:
                (live.path / 'release').touch()
            assert response.read() == b'\ndata: [DONE]\n\n'
            assert pending.result()['engine'] == 'hy41'
    finally:
        conn.close()


@pytest.mark.parametrize('live', [['--idle-timeout', '0.25']], indirect=True)
def test_idle_unload(live):
    pid = live.call(CHAT, {'model': 'qwen4'})['pid']
    wait_for(lambda: live.status()['active_model'] is None and (live.path / f'{pid}.clean').exists())
    assert live.call(CHAT, {'model': 'qwen4'})['pid'] != pid
    live.exited(pid)


@pytest.mark.parametrize('live', [['--cooldown-cmd', shlex.join([
    sys.executable, '-c', "from pathlib import Path; assert list(Path('.').glob('*.clean')); Path('cooled').touch()"
])]], indirect=True)
def test_cooldown_after_stop(live):
    live.call(CHAT, {'model': 'qwen4'})
    assert not (live.path / 'cooled').exists()
    live.call(CHAT, {'model': 'hy41'})
    assert (live.path / 'cooled').exists()


def test_shutdown_during_stream(live):
    pid = live.call(CHAT, {'model': 'qwen4'})['pid']
    conn = live.connect()
    try:
        conn.request('POST', CHAT, json.dumps({'model': 'qwen4', 'stream': True}))
        with conn.getresponse() as response:
            assert response.readline() == b'data: first\n'
            live.process.terminate()
            assert live.process.wait(timeout=3) == 0
            live.exited(pid)
    finally:
        conn.close()


def test_failed_launch_recovers(live):
    script = live.path / 'fake.py'
    script.write_text('raise SystemExit(1)')
    live.call(CHAT, {'model': 'qwen4'}, 502)
    assert live.status()['active_model'] is None
    assert live.status()['switch_count'] == 0
    script.write_text(FAKE)
    assert live.call(CHAT, {'model': 'hy41'})['engine'] == 'hy41'


def test_dry_run(client):
    (client.path / 'engines.json').write_text(json.dumps({'models': ['deepseek', 'mistral-nano']}))
    def dry():
        return subprocess.run(client.cmd + ['--dry-run'], cwd=client.path, capture_output=True, timeout=3)
    result = dry()
    assert result.returncode == 0
    aliases = json.loads(result.stdout)['routes']
    assert aliases['ds41'] == 'deepseek' and aliases['mistral-5-nano'] == 'mistral-nano'
    client.profiles.write_text('{"profiles":{"bad":42}}')
    assert dry().returncode != 0
