# SPDX-License-Identifier: AGPL-3.0-only
"""Offline CLI and in-memory HTTP fixtures. No listeners, engine or API calls."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from email.message import Message
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import vegajet_router as router


def cli(*args, rc=0):
    p = subprocess.run([sys.executable, '-B', str(ROOT / 'vegajet-run'), *args],
                       capture_output=True, text=True, timeout=10)
    assert p.returncode == rc, (p.stdout, p.stderr)
    return json.loads(p.stdout)


def test_dry_profile():
    result = cli('router', '--dry-run', '--profile', 'hy41-long-1m')
    assert result['routes']['hy4.1-flash'] == 'hy41'
    assert result['hy41_long_profiles']['hy41-long-1m'] == 1048576
    assert result['active_model'] is None


def evidence():
    trace = dict(identity=dict(model='hy41', weights='stock', prompt_sha256='0'*64,
                               target_sha256='1'*64, ctx=262144, kv='q8', temperature=0,
                               output_budget=32), drafts=False, prefix_reuse=False,
                 token_ids=[32, 64], best_logit_bits=[['3f800000']*3, ['40000000']*3],
                 state_sha256=['a'*64, 'b'*64, 'c'*64], eos=False, stop_cause='tool_calls',
                 tool_calls=[dict(name='record', arguments={'a': 1, 'b': 2})], truncated=False)
    data = {k: deepcopy(trace) for k in ('cold_1', 'cold_2', 'warm_1', 'warm_2', 'shipping', 'candidate')}
    data['candidate'].update(drafts=True, request_id='ignored')
    data['candidate']['tool_calls'][0]['arguments'] = '{"b":2, "a":1}'
    return data


@pytest.mark.parametrize('case', ['pass', 'missing', 'ids', 'bits', 'nonfinite', 'state', 'stop',
                                  'tool', 'identity', 'control', 'truncated', 'missing_bits'])
def test_exact(tmp_path, case):
    data = evidence()
    candidate = data['candidate']
    if case == 'missing':
        del data['cold_2']
    elif case == 'ids':
        candidate['token_ids'][1] += 1
    elif case == 'bits':
        data['warm_2']['best_logit_bits'][0][2] = '3f800001'
    elif case == 'nonfinite':
        candidate['best_logit_bits'][1][0] = 'ff800000'
    elif case == 'state':
        data['shipping']['state_sha256'].reverse()
    elif case == 'stop':
        candidate['stop_cause'] = 'stop'
    elif case == 'tool':
        candidate['tool_calls'][0]['arguments'] = '{"a":true,"b":2}'
    elif case == 'identity':
        candidate['identity']['weights'] = 'overlay'
    elif case == 'control':
        data['cold_1']['prefix_reuse'] = True
    elif case == 'truncated':
        candidate['truncated'] = True
    elif case == 'missing_bits':
        del candidate['best_logit_bits']
    path = tmp_path / 'evidence.json'
    path.write_text(json.dumps(data))
    report = cli('verify', '--exact', '--input', str(path), rc=0 if case == 'pass' else 6)
    assert report['scope'] == 'exact-traces'
    assert report['status'] == ('PASS' if case == 'pass' else 'FAIL')
    if case == 'bits':
        assert not report['checks']['warm_2.best_logit_bits'] and report['checks']['warm_2.token_ids']


def test_metrics_not_exact(tmp_path):
    metrics = dict(token_matches=640, token_total=640, mean_kl=0, needle_hits=3,
                   needle_total=3, tool_call_json='{"value":42}')
    path = tmp_path / 'metrics.json'
    path.write_text(json.dumps(metrics))
    assert cli('verify', '--input', str(path))['scope'] == 'metrics'
    assert cli('verify', '--exact', '--input', str(path), rc=6)['status'] == 'FAIL'
    for key in metrics:
        path.write_text(json.dumps({k: v for k, v in metrics.items() if k != key}))
        assert cli('verify', '--input', str(path), rc=6)['status'] == 'FAIL'


@pytest.fixture
def rig(monkeypatch):
    engines = ROOT / 'engines'
    args = SimpleNamespace(config=engines / 'engines.json', profiles=engines / 'vegajet_profiles.json',
                           profile=None, backend_cmd_template='fixture {model} {backend_port}',
                           cooldown_cmd=None, backend_port=8081, start_timeout=2, stop_timeout=1, idle_timeout=0)
    r = router.Router(args)
    events, timeouts = [], []
    health = dict(status='ok', model='hy4.1-flash', context=262144, active_slots=1)
    entered, release = threading.Event(), threading.Event()
    release.set()

    def launch(command, **kwargs):
        events.append(('start', command))
        return SimpleNamespace(poll=lambda: None)

    class Connection:
        def __init__(self, *args, **kwargs):
            self.timeout = kwargs['timeout']

        def connect(self):
            self.sock = MagicMock()
            self.sock.settimeout.side_effect = lambda value: setattr(self, 'timeout', value)

        def request(self, method, path, body=None, headers=None):
            self.method = method
            if method == 'POST':
                timeouts.append(self.timeout)
                events.append(('post', path, json.loads(body), headers))

        def getresponse(self):
            response = MagicMock(status=200, headers={}, chunked=False)
            response.__enter__.return_value = response
            response.read.return_value = json.dumps(health).encode()
            def chunks():
                yield b'data: first\n\n'
                entered.set()
                assert release.wait(3)
                yield b'data: [DONE]\n\n'
                yield b''
            response.read1.side_effect = chunks()
            return response

        def close(self):
            events.append(('close', self.method))

    monkeypatch.setattr(router.subprocess, 'Popen', launch)
    monkeypatch.setattr(router.socket, 'socket', MagicMock())
    monkeypatch.setattr(router, 'terminate', lambda *_: events.append(('stop',)))
    monkeypatch.setattr(router.http, 'HTTPConnection', Connection)
    return SimpleNamespace(router=r, events=events, timeouts=timeouts, health=health, entered=entered, release=release)


def post(rig, model='hy41-flash', profile='hy41-long-256k', path='/v1/chat/completions',
         cancel=False, **kwargs):
    data = dict(model=model, messages=[], **kwargs)
    if profile is not None:
        data['vegajet_profile'] = profile
    body = json.dumps(data).encode()
    h = object.__new__(router.Handler)
    h.server = SimpleNamespace(router=rig.router)
    h.path = path
    h.headers = Message()
    h.headers['Content-Length'] = str(len(body))
    h.headers['anthropic-version'] = 'test'
    h.disconnected = lambda: False
    h.rfile, h.wfile = BytesIO(body), BytesIO()
    if cancel:
        h.wfile = MagicMock()
        h.wfile.write.side_effect = BrokenPipeError
    h.send_response = lambda status: setattr(h, 'code', status)
    h.send_header = h.end_headers = lambda *_: None
    h.do_POST()
    return h.code, h.wfile.getvalue()


@pytest.mark.parametrize('profile,ctx', [('hy41-long-256k', 262144), ('hy41-long-512k', 524288),
                                         ('hy41-long-1m', 1048576), ('long-1m', 1048576)])
def test_context_and_payload(rig, profile, ctx):
    rig.health['context'] = ctx
    assert post(rig, profile=profile, reasoning_effort='no_think')[0] == 200
    assert rig.events[0][1][-4:] == ['--ctx', str(ctx), '--chats', '1']
    assert rig.events[2][2] == dict(model='hy41', messages=[], temperature=0, top_p=1,
                                     min_p=0, reasoning_effort='no_think')
    assert rig.router.status()['active_context'] == ctx
    assert post(rig, profile=profile)[0] == 200
    assert rig.router.switches == 1


@pytest.mark.parametrize('params', [dict(profile='unknown'), dict(profile='coding-single'),
                                    dict(profile='swarm-10'), dict(model='qwen4'), dict(chats=4),
                                    dict(ctx=262143), dict(temperature=.1), dict(max_thinking_tokens=1),
                                    dict(thinking={'budget_tokens': 1024}),
                                    dict(chat_template_kwargs={'thinking_budget': 12})])
def test_bad_admission(rig, params):
    assert post(rig, **params)[0] == 400
    assert not rig.events


def test_no_think_direct_equivalence(rig):
    rig.health['context'] = 1048576
    template = {'enable_thinking': False}
    assert post(rig, profile='long-1m', chat_template_kwargs=template)[0] == 200
    payload = rig.events[2][2]
    assert payload['chat_template_kwargs'] == template and 'reasoning_effort' not in payload


def test_four_private_slots_not_http_clients():
    with pytest.raises(ValueError, match='one active slot'):
        router.resolve('hy41', 'four', {'ctx': 262144, 'chats': 4}, {})


@pytest.mark.parametrize('bad', [{'context': 262143}, {'model': 'qwen4'}, {'active_slots': 4}, {'status': 'loading'}])
def test_misreported_backend(rig, bad):
    rig.health.update(bad)
    assert post(rig)[0] == 502
    assert rig.events[-1] == ('stop',) and rig.router.active is None
    assert not rig.router.switches


def test_switch_after_drain(rig):
    rig.release.clear()
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(post, rig, stream=True)
        assert rig.entered.wait(2)
        rig.health['context'] = 1048576
        try:
            second = pool.submit(post, rig, profile='hy41-long-1m')
            assert rig.router.lease.locked() and not second.done()
            assert rig.router.status()['active_context'] == 262144
            rig.router.maintain()
            assert ('stop',) not in rig.events
        finally:
            rig.release.set()
        assert first.result()[1].endswith(b'data: [DONE]\n\n')
        assert second.result()[0] == 200
    assert rig.events.index(('close', 'POST')) < rig.events.index(('stop',))
    assert rig.router.switches == 2 and rig.router.context == 1048576


def test_closed_router_never_relaunches(rig):
    assert post(rig)[0] == 200
    rig.router.shutdown()
    assert post(rig)[0] == 502
    assert rig.router.switches == 1 and rig.router.proc is None


def test_cancel_and_switch(rig):
    post(rig, stream=True, cancel=True)
    assert rig.events[-1] == ('close', 'POST') and not rig.router.lease.locked()
    assert post(rig, model='qwen4-35b-a3b', profile=None, path='/v1/messages')[0] == 200
    assert rig.events[-2][1:] == ('/v1/messages', {'model': 'qwen4', 'messages': []}, {'anthropic-version': 'test'})
    assert rig.router.switches == 2
    rig.router.shutdown()
    assert rig.router.active is None and rig.events.count(('stop',)) == 2
