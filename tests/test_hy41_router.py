# SPDX-License-Identifier: AGPL-3.0-only
"""Loopback CPU fixtures for HY41 profile admission, cancellation and tools."""
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from .test_router import CHAT, Client, wait_for
from .test_vegajet_protocol import post, rig


ROOT = Path(__file__).resolve().parents[1]
HY = ROOT / 'tools/hy41'
BACKEND = r'''
import json, os, select, signal, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
model, port, *flags = sys.argv[1:]
started = time.monotonic_ns()
def stop(*args):
    Path(str(os.getpid()) + '.clean').touch()
    sys.exit(0)
signal.signal(signal.SIGINT, stop)
class Backend(BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def do_GET(self):
        if model != 'hy41':
            self.send_response(200)
            self.end_headers()
            return
        assert self.path == '/health'
        mode = Path('health').read_text() if Path('health').exists() else 'ok'
        health = dict(status='ok', model=model, context=int(flags[flags.index('--ctx') + 1]),
                      active_slots=int(flags[flags.index('--chats') + 1]), parked_slots=0)
        if '--attached' in flags:
            now = time.monotonic_ns()
            health.update(model='hy4.1-flash', weights='stock', up_seconds=(now-started)//10**9,
                          temperature=[42,49,103,0,now])
            if mode == 'stale':
                health['temperature'][-1] -= 900_000_000
            elif mode == 'restart':
                health['up_seconds'] += 10
            elif mode == 'paused':
                health['temperature'][3] = 1
            elif mode == 'hot':
                health['temperature'][2] = 126
            elif mode == 'weights':
                health['weights'] = 'uncensored'
        if mode == 'warming':
            Path('warming').write_text(str(os.getpid()))
            self.send_response(503)
            self.end_headers()
            return
        if mode == 'missing':
            del health['active_slots']
        if mode == 'boolean':
            health['active_slots'] = True
        if mode == 'wrong':
            health['active_slots'] = 4
        if mode == 'short':
            health['context'] -= 128
        raw = json.dumps(health)
        if mode == 'duplicate':
            raw = '{"active_slots":4,' + raw[1:]
        if mode == 'oversized':
            raw = raw.ljust(65537)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(raw.encode())
    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if '--attached' in flags:
            with Path('forwarded').open('a') as out:
                print(json.dumps([self.path,data]), file=out)
        stage = data.get('stage')
        if not stage:
            self.send_response(200)
            if model != 'hy41':
                self.send_header('X-VJ-Template-Key', 'unrelated')
            self.end_headers()
            self.wfile.write(json.dumps(dict(pid=os.getpid(), data=data, got_key='X-VJ-Template-Key' in self.headers)).encode())
            return
        if stage != 'preheader':
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            if stage == 'chunked':
                self.send_header('Transfer-Encoding', 'chunked')
            self.end_headers()
            body = b'data: first\n\n'
            if stage == 'chunked':
                body = b'%x\r\n' % len(body) + body + b'\r\n'
            self.wfile.write(body)
            self.wfile.flush()
        peer = select.poll()
        peer.register(self.connection, select.POLLERR | select.POLLHUP | select.POLLRDHUP)
        Path('blocked').touch()
        for _ in range(500):
            if peer.poll(20):
                Path('disconnected').touch()
                return
            if Path('release').exists():
                self.wfile.write(b'data: [DONE]\n\n')
                return
with ThreadingHTTPServer(('127.0.0.1', int(port)), Backend) as server:
    server.serve_forever()
'''


@pytest.fixture
def client(tmp_path):
    c = Client(tmp_path)
    c.profiles = ROOT / 'engines/vegajet_profiles.json'
    c.cmd[c.cmd.index('--profiles') + 1] = str(c.profiles)
    c.cmd[c.cmd.index('--start-timeout') + 1] = '10'
    (tmp_path / 'fake.py').write_text(BACKEND)
    proc = subprocess.Popen(c.cmd, cwd=tmp_path)
    try:
        def ready():
            assert proc.poll() is None
            try:
                return c.status()
            except ConnectionRefusedError:
                return False
        wait_for(ready)
        yield c
    finally:
        if proc.poll() is None:
            proc.terminate()
        assert proc.wait(timeout=8) == 0


def test_hy41_read_timeout_covers_long_ingest(rig):
    assert post(rig)[0] == 200
    assert post(rig, model='qwen4', profile=None)[0] == 200
    assert rig.timeouts == [21600, 600]


@pytest.mark.parametrize('bad', ['missing', 'boolean', 'wrong', 'short', 'duplicate', 'oversized'])
def test_health_requires_measured_capacity(client, bad):
    (client.path / 'health').write_text(bad)
    client.call(CHAT, {'model': 'hy41', 'vegajet_profile': 'hy41-long-1m'}, 502)
    state = client.status()
    assert state['switch_count'] == 0 and state['active_slots'] is None
    assert state['active_context'] is None


@pytest.fixture
def attachment(tmp_path):
    """Run the real router over an existing loopback fixture. No backend command is allowed."""
    c = Client(tmp_path)
    c.profiles = ROOT / 'engines/vegajet_profiles.json'
    c.cmd[c.cmd.index('--profiles')+1] = str(c.profiles)
    c.cmd[c.cmd.index('--backend-cmd-template')+1] = 'unreachable-backend-command'
    (tmp_path/'fake.py').write_text(BACKEND)
    service = subprocess.Popen([sys.executable,'fake.py','hy41',str(c.backend),'--ctx','262144',
                                '--chats','1','--attached'], cwd=tmp_path)
    router = None
    try:
        def health():
            conn = http.client.HTTPConnection('127.0.0.1', c.backend, timeout=1)
            try:
                assert service.poll() is None
                conn.request('GET','/health')
                with conn.getresponse() as r:
                    return json.load(r)
            except ConnectionRefusedError:
                return None
            finally:
                conn.close()
        wait_for(health)
        cards = [dict(uid=('%016x' % num), watts=200, mem_mC=42000, junction_mC=49000,
                      errors={key:dict(ue=0,de=0) for key in ('umc','gfx','sdma','mmhub')}) for num in (1,2,3)]
        launch = dict(host='a'*64, job='b'*32, initial=dict(cards=cards),
                      command=['python3','-IB','/fixture/vegajet-run','serve','hy41',
                               '--port',str(c.backend),'--ctx','262144','--stock'])
        (tmp_path/'ready.json').write_text(json.dumps(dict(launch=launch,health=health())))
        c.cmd += ['--attach-hy41-context','262144','--attach-hy41-ready','ready.json',
                  '--attach-hy41-weights','stock','--profile','hy41-long-256k']
        router = subprocess.Popen(c.cmd,cwd=tmp_path)
        def ready():
            assert router.poll() is None
            try:
                return c.status()
            except ConnectionRefusedError:
                return None
        wait_for(ready)
        c.fixture_pid = service.pid
        yield c
    finally:
        try:
            if router is not None:
                if router.poll() is None:
                    router.terminate()
                assert router.wait(timeout=8)==0
                assert service.poll() is None
        finally:
            if service.poll() is None:
                service.terminate()
            service.wait(timeout=8)


RAW = '/v1/completions'


def test_raw_endpoint_never_starts_an_engine(client):
    conn = client.connect()
    try:
        conn.request('POST', '/v1/completions', json.dumps(dict(model='hy41',prompt=[5,6])))
        with conn.getresponse() as response:
            assert response.status == 404
            response.read()
    finally:
        conn.close()
    assert client.status()['switch_count'] == 0


def test_attached_raw_prompt_and_negative_admission(attachment):
    c = attachment
    base = dict(model='hy4.1-flash',prompt=[543,0,218,218],return_token_ids=True,
                temperature=0,prefix_cache='off',drafts=True)
    for changed in (dict(prompt=[]), dict(prompt=[1,True]), dict(prompt=[1.0]),
                    dict(prompt=[-1]), dict(prompt=2), dict(prompt=[120832]), dict(prompt=[2**32]), dict(prompt=['1']),
                    dict(max_tokens=0), dict(max_tokens=True), dict(max_tokens=262141), dict(max_completion_tokens=262141),
                    dict(template_cache=True), dict(tool_retries=1), dict(reasoning_history='preserve'),
                    dict(messages=[]), dict(tools=[]), dict(temperature=.25), dict(ctx=4096),
                    dict(vegajet_profile='hy41-long-1m')):
        c.call(RAW,{**base,**changed},400)
    c.call(RAW,dict(model='hy41'),400)
    c.call(RAW,{**base,'model':'qwen4'},404)
    assert not (c.path/'forwarded').exists()
    for prompt in ([0,1,1,90000,120831], 'A β test'):
        values = {**base,'prompt':prompt}
        response = c.call(RAW, values)
        assert response['pid']==c.fixture_pid
        assert response['data']==dict(values, model='hy41', top_p=1, min_p=0)
    assert c.status()['switch_count']==0
    assert len((c.path/'forwarded').read_text().splitlines())==2


@pytest.mark.parametrize('bad',['stale','wrong','short','paused','hot','weights','restart'])
def test_raw_denies_bad_attachment(attachment,bad):
    (attachment.path/'health').write_text(bad)
    attachment.call(RAW,dict(model='hy41',prompt=[1]),502)
    assert not (attachment.path/'forwarded').exists()
    assert attachment.status()['switch_count']==0


def test_raw_denies_ambiguous_headers(attachment):
    c = attachment
    data = b'{"model":"hy41","prompt":[3]}'
    for headers in ({'X-VJ-Template-Key':'private'},
                    {'Content-Length':'+'+str(len(data))},
                    {'Content-Length':str(len(data))[0]+'_'+str(len(data))[1:]}):
        conn = c.connect()
        try:
            conn.request('POST',RAW,data,headers)
            with conn.getresponse() as r:
                assert r.status==400
                r.read()
        finally:
            conn.close()
    assert not (c.path/'forwarded').exists()


@pytest.mark.parametrize('stage',['preheader','chunked'])
def test_attached_raw_cancel_and_refill(attachment, stage):
    c = attachment
    conn = c.connect()
    query = dict(model='hy41',prompt=[44,13,22],stage=stage)
    try:
        conn.request('POST',RAW,json.dumps(query))
        wait_for((c.path/'blocked').exists)
        if stage == 'chunked':
            with conn.getresponse() as response:
                assert float(response.getheader('X-VJ-Router-Queue-Ms')) >= 0
                assert response.readline()==b'data: first\n'
    finally:
        conn.close()
    wait_for((c.path/'disconnected').exists,timeout=2)
    assert c.call(RAW,dict(model='hy41',prompt=[76]))['pid']==c.fixture_pid
    records=[json.loads(line) for line in (c.path/'forwarded').read_text().splitlines()]
    assert [r[0] for r in records]==[RAW,RAW]
    assert [r[1]['prompt'] for r in records]==[query['prompt'],[76]]
    assert c.status()['switch_count']==0


def test_native_default_and_explicit_profiles(client):
    for profile, ctx in ((None, 1048576), ('hy41-long-256k', 262144), ('hy41-long-512k', 524288)):
        body = {'model': 'hy4.1-flash'}
        if profile:
            body['vegajet_profile'] = profile
        result = client.call(CHAT, body)
        assert not {'ctx', 'chats', 'vegajet_profile'}.intersection(result['data'])
        state = client.status()
        assert state['active_context'] == ctx and state['active_slots'] == 1
        assert state['waiting_requests'] == 0


@pytest.mark.parametrize('stage', ['preheader', 'stream', 'chunked'])
def test_cancel_before_headers_and_between_events(client, stage):
    conn = client.connect()
    try:
        conn.request('POST', CHAT, json.dumps({'model': 'hy41', 'stage': stage}))
        if stage == 'preheader':
            wait_for((client.path / 'blocked').exists)
        else:
            with conn.getresponse() as r:
                assert float(r.getheader('X-VJ-Router-Queue-Ms')) >= 0
                assert r.readline() == b'data: first\n'
    finally:
        conn.close()
    wait_for((client.path / 'disconnected').exists, timeout=2)
    assert client.call(CHAT, {'model': 'hy41'})['data']['model'] == 'hy41'
    assert client.status()['switch_count'] == 1


def test_cancel_during_boot(client):
    (client.path / 'health').write_text('warming')
    conn = client.connect()
    conn.request('POST', CHAT, json.dumps({'model': 'hy41'}))
    try:
        marker = client.path / 'warming'
        wait_for(lambda: marker.exists() and marker.stat().st_size)
        pid = int(marker.read_text())
    finally:
        conn.close()
    wait_for((client.path / f'{pid}.clean').exists, timeout=3)
    assert client.status()['switch_count'] == 0
    (client.path / 'health').write_text('ok')
    assert client.call(CHAT, {'model': 'hy41'})['pid'] != pid


def test_abandoned_waiter_cannot_switch_model(client):
    first, next_client = client.connect(), client.connect()
    try:
        first.request('POST', CHAT, json.dumps({'model': 'hy41', 'stage': 'stream'}))
        with first.getresponse() as r:
            assert r.readline() == b'data: first\n'
            next_client.request('POST', CHAT, json.dumps({'model': 'qwen4'}))
            wait_for(lambda: client.status()['waiting_requests'] == 1)
            next_client.close()
            wait_for(lambda: client.status()['waiting_requests'] == 0)
            (client.path / 'release').touch()
            assert r.read().endswith(b'data: [DONE]\n\n')
    finally:
        first.close()
        next_client.close()
    assert client.call(CHAT, {'model': 'hy41'})['data']['model'] == 'hy41'
    assert client.status()['switch_count'] == 1


@pytest.mark.parametrize('payload', [b'{"model":"hy41","model":"qwen4"}',
                                     b'{"model":"hy41","tools":[{"name":"a","name":"b"}]}',
                                     b'{"model":"hy41","temperature":1e999}'])
def test_ambiguous_request_never_launches(client, payload):
    conn = client.connect()
    try:
        conn.request('POST', CHAT, payload)
        with conn.getresponse() as r:
            assert r.status == 400
            r.read()
    finally:
        conn.close()
    assert client.status()['switch_count'] == 0


def test_hy41_key_cannot_reach_other_models(client):
    conn = client.connect()
    try:
        conn.request('POST', CHAT, json.dumps({'model': 'qwen4'}), {'X-VJ-Template-Key': 'private'})
        with conn.getresponse() as r:
            assert r.status == 200 and not json.load(r)['got_key']
            assert r.getheader('X-VJ-Template-Key') is None
    finally:
        conn.close()


def test_messages_errors_before_launch(client):
    for data, status, kind in (({'model': 'wrong'}, 404, 'not_found_error'),
                               ({'model': 'hy41', 'ctx': 16}, 400, 'invalid_request_error')):
        err = client.call('/v1/messages', data, status)
        assert err['type'] == 'error' and err['error']['type'] == kind
    assert client.status()['switch_count'] == 0


@pytest.mark.parametrize('which', ['key', 'length'])
def test_duplicate_credential_or_length_headers(client, which):
    conn = client.connect()
    try:
        data = json.dumps({'model': 'hy41'}).encode()
        conn.putrequest('POST', CHAT)
        conn.putheader('Content-Length', str(len(data)))
        conn.putheader('X-VJ-Template-Key', 'first')
        if which == 'key':
            conn.putheader('x-vj-template-key', 'second')
        else:
            conn.putheader('content-length', str(len(data)))
        conn.endheaders(data)
        with conn.getresponse() as r:
            assert r.status == 400
            r.read()
    finally:
        conn.close()
    assert client.status()['switch_count'] == 0


def test_real_hy41_handler_with_scripted_pipe(client, monkeypatch):
    """Same staged HTTP application directly and via the router. No GPU backend."""
    path = os.environ.get('HY41_TEST_TOKENIZER')
    if not path:
        pytest.skip('set HY41_TEST_TOKENIZER to the pinned tokenizer.json')
    pytest.importorskip('jsonschema')
    monkeypatch.syspath_prepend(str(HY))
    from hy41_text import Tokenizer
    from test_messages import build
    from test_tool_integrity import READ, call, read, wrap

    tok = Tokenizer(path)
    for filename in ('hy41_serve.py', 'hy41_text.py', 'hy41_messages.py', 'chat_template.jinja', 'page.html'):
        shutil.copyfile(HY / filename, client.path / filename)
    build(client.path / 'chat_normalize.so')
    (client.path / 'tokenizer.json').symlink_to(Path(path).resolve())
    (client.path / 'arm.txt').write_text('protocol-fixture')
    fixture = client.path / 'pipe_fixture.py'
    shutil.copyfile(HY / 'test_tool_integrity.py', fixture)
    fixture.chmod(0o700)
    # Translate the runner's --chats 1 to the serial adapter. Only the CPU
    # fixture supplies TOK/END frames and only test inputs reach the socket.
    (client.path / 'fake.py').write_text(r'''
import os, sys
from pathlib import Path
model, port, *flags = sys.argv[1:]
assert model == 'hy41' and flags == ['--ctx', '262144', '--chats', '1']
os.environ['HY41_PIPE_FIXTURE'] = str(Path.cwd())
os.execv(sys.executable, [sys.executable, '-B', 'hy41_serve.py', '--port', port,
    '--ctx', flags[1], '--stock', '--engine', str(Path.cwd() / 'pipe_fixture.py')])
''')

    def request(num, output, routed=True, key=None, cancel=False, messages=False):
        terminal = 'wait' if cancel else 'stop'
        frames = dict(ids=tok.encode(output), width=3, status=terminal)
        (client.path / str(num)).write_text(json.dumps(frames))
        data = dict(model='hy41', messages=[dict(role='user', content='read')], tools=[READ],
                    reasoning_effort='no_think', prefix_cache='off', template_cache=True,
                    stream=cancel, tool_choice='required', max_tokens=128)
        if messages:
            data.update(tool_choice={'type': 'any'}, tools=[
                dict(name='read', input_schema=READ['function']['parameters'])])
        if routed:
            data['vegajet_profile'] = 'hy41-long-256k'
        headers = {'X-VJ-Template-Key': key} if key else {}
        port = client.port if routed else client.backend
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        try:
            conn.request('POST', '/v1/messages' if messages else CHAT, json.dumps(data), headers)
            with conn.getresponse() as r:
                if cancel:
                    assert r.status == 200 and b'tool_calls' not in r.readline()
                    wait_for((client.path / f'gen-{num}').exists)
                    return
                return r.status, json.loads(r.read()), r.getheader('X-VJ-Template-Key')
        finally:
            conn.close()

    code, routed, ticket = request(0, wrap(read('x')))
    assert code == 200 and ticket and routed['timings']['template_tokens_reused'] == 0
    code, direct, same = request(1, wrap(read('x')), False, ticket)
    assert code == 200 and same == ticket and direct['timings']['template_tokens_reused'] > 0
    canon = lambda obj: obj['choices'][0]['message']['tool_calls'][0]['function']
    assert canon(routed) == canon(direct) == {'name': 'read', 'arguments': '{"path": "x"}'}
    digest = lambda n: (client.path / f'gen-{n}').read_text().split()[3]
    assert digest(0) == digest(1)
    for n, via_router in ((2, False), (3, True)):
        code, result, _ = request(n, wrap(read(), call()), via_router)
        assert code == 502 and result['error']['type'] == 'invalid_tool_output'
        assert 'choices' not in result
    request(4, wrap(read('aborted')), cancel=True)
    wait_for((client.path / 'stop-4').exists, timeout=3)
    assert (client.path / 'stop-4').read_text().split()[1] == (client.path / 'gen-4').read_text().split()[0]
    code, fresh, _ = request(5, wrap(read('fresh')))
    assert code == 200 and json.loads(canon(fresh)['arguments']) == {'path': 'fresh'}
    code, msg, again = request(6, wrap(read('x')), key=ticket, messages=True)
    assert code == 200 and again == ticket and msg['timings']['template_tokens_reused'] > 0
    assert msg['stop_reason'] == 'tool_use' and msg['content'][0]['input'] == {'path': 'x'}
    assert digest(6) == digest(0)
    code, direct_msg, _ = request(7, wrap(read('x')), routed=False, messages=True)
    assert code == 200 and direct_msg['content'][0]['input'] == msg['content'][0]['input']
    assert digest(7) == digest(0)
    code, err, _ = request(8, wrap(read(), call()), messages=True)
    assert code == 502 and err['type'] == 'error' and err['error']['code'] == 'invalid_tool_output'
    assert 'content' not in err
    assert client.status()['switch_count'] == 1
