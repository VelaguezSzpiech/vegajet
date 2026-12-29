# SPDX-License-Identifier: AGPL-3.0-only
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parent.parent
HERE = REPO / 'tools'
sys.path.insert(0, str(HERE))
import vegajet_onboard as onboard
import vegajet_verify as verify


def string(text):
    data = text.encode()
    return struct.pack('<Q', len(data)) + data


@pytest.fixture(params=[2, 3])
def gguf(tmp_path, request):
    entries = []

    def add(key, kind, value):
        entries.append(string(key) + struct.pack('<I', kind) + value)

    add('general.architecture', 8, string('qwen4'))
    add('general.name', 8, string('Test Δ'))
    add('tokenizer.ggml.tokens', 9, struct.pack('<IQ', 8, 2) + string('a') + string('b'))
    add('tokenizer.ggml.scores', 9, struct.pack('<IQ', 6, 100000) + bytes(400000))
    for key, value in {'block_count': 32, 'attention.head_count': 32,
                       'attention.head_count_kv': 8, 'embedding_length': 4096,
                       'expert_count': 64, 'expert_used_count': 4, 'context_length': 131072}.items():
        add('qwen4.' + key, 4, struct.pack('<I', value))
    add('qwen4.rope.scaling.type', 8, string('yarn'))
    for kind, fmt in enumerate('BbHhIif?xxQqd'):
        if fmt != 'x':
            add('test.' + fmt, kind, struct.pack('<' + fmt, -1 if fmt in 'bhiq' else 1))
    add('tokenizer.chat_template', 8, string('{{ messages }}'))
    header = struct.pack('<4sIQQ', b'GGUF', request.param, 1, len(entries)) + b''.join(entries)
    tensor = string('output.weight') + struct.pack('<IQQIQ', 2, 4, 2, 0, 0)
    data = header + tensor
    path = tmp_path / 'fixture.gguf'
    path.write_bytes(data + bytes(-len(data) % 32) + struct.pack('<8f', *range(8)))
    return path


def cli(script, *args, rc=0):
    proc = subprocess.run([str(HERE / script), *map(str, args)], capture_output=True, text=True)
    assert proc.returncode == rc, (proc.stdout, proc.stderr)
    return json.loads(proc.stdout)


def test_parse(gguf):
    meta = onboard.parse_gguf_header(gguf)
    assert meta['version'] in (2, 3) and meta['tensor_count'] == 1
    assert meta['kv_count'] == 24
    assert meta['general.name'] == 'Test Δ'
    assert meta['qwen4.expert_count'] == 64
    assert meta['qwen4.rope.scaling.type'] == 'yarn'
    assert meta['tokenizer.chat_template'] == '{{ messages }}'
    assert meta['test.q'] == -1 and meta['test.?'] is True and meta['test.d'] == 1.0
    assert 'tokenizer.ggml.scores' not in meta


@pytest.mark.parametrize('bad', [b'NOPE' + bytes(20), b'GGUF' + bytes(20),
                                 struct.pack('<4sIQQ', b'GGUF', 3, 0, 1) + string('test') +
                                 struct.pack('<IIQ', 9, 4, 2**63)])
def test_invalid(tmp_path, bad):
    path = tmp_path / 'bad.gguf'
    path.write_bytes(bad)
    with pytest.raises(ValueError):
        onboard.parse_gguf_header(path)


@pytest.mark.parametrize('arch,moe,family', [('qwen4', True, 'qwen4/gdn'), ('hy4.1', True, 'hy41/engram'),
    ('deepseek2', True, 'deepseek/mla'), ('nemochonk', True, 'mistral-nano/moe'),
    ('other', True, 'generic-moe'), ('other', False, 'generic-dense')])
def test_family(arch, moe, family):
    result = onboard.classify_architecture({'general.architecture': arch, arch + '.expert_count': int(moe) * 8})
    assert result['family'] == family and len(result['inherited']) == 5
    assert bool(result['missing_kernels']) == family.startswith('generic')


def test_plan(gguf):
    report = cli('vegajet_onboard.py', 'plan', gguf, '--json', '--chats', 10, '--ctx', 131073)
    assert report['single']['ctx'] == 131072
    assert not report['requested']['feasible']
    assert report['kv_bytes_per_token_per_card'] == 32 * 3 * 256 * 3 // 4
    for n in (10, 30):
        expected = min(131072, report['free_bytes_per_card'] // (18432 * n)) // 1024 * 1024
        assert report['swarm'][str(n)]['ctx'] == expected
    meta = onboard.parse_gguf_header(gguf)
    for width in (.75, 1, 2):
        weights = 3 * (2**30 - int(32 * 3 * 256 * width * 1024))
        result = onboard.plan_vram(meta, weights, 3, 1, width, chats=1, ctx=1024)
        assert result['requested']['feasible'] and result['single']['ctx'] == 1024
        assert not onboard.plan_vram(meta, weights + 1, 3, 1, width, ctx=1024)['requested']['feasible']
    assert not onboard.plan_vram(meta, 100 * 2**30)['single']['feasible']


def test_onboard(tmp_path, gguf):
    out = tmp_path / 'out'
    report = cli('vegajet_onboard.py', 'onboard', gguf, '--name', 'demo', '--out-dir', out, '--json')
    entry = json.loads((out / 'engine_entry.json').read_text())['demo']
    profile = json.loads((out / 'climb_profile.json').read_text())
    assert entry['model_id'] == profile['engine'] == 'demo'
    assert entry['max_ctx'] == report['swarm']['30']['ctx']
    assert profile['base_spec'] and profile['repo_dir']
    assert any('vj climb-init demo' in line for line in report['day_0'])
    assert str(tmp_path) not in json.dumps([entry, profile, report])


GOOD = dict(token_matches=630, token_total=640, mean_kl=0.0019, needle_hits=3,
            needle_total=3, tool_call_json='{"value":42}')


@pytest.mark.parametrize('change,failed', [({}, None), ({'token_matches': 600}, 'token_parity'),
    ({'token_total': 639}, 'token_parity'), ({'mean_kl': 0.01}, 'mean_kl'),
    ({'mean_kl': .002}, 'mean_kl'), ({'mean_kl': -1}, 'mean_kl'),
    ({'tool_call_json': 'oops'}, 'tool_call_json'), ({'tool_call_json': '[]'}, 'tool_call_json'),
    ({'tool_call_json': {'function': {'name': 'record', 'arguments': '{'}}}, 'tool_call_json'),
    ({'needle_hits': 2}, 'needle_recall')])
def test_verify(tmp_path, change, failed):
    path = tmp_path / 'results.json'
    path.write_text(json.dumps({**GOOD, **change}))
    report = cli('vegajet_verify.py', '--input', path, rc=6 if failed else 0)
    assert report['status'] == ('FAIL' if failed else 'PASS')
    assert [k for k, v in report['checks'].items() if not v] == ([failed] if failed else [])


def test_live(monkeypatch, capsys, tmp_path):
    def respond(request, timeout):
        body = json.loads(request.data)
        prompt = body['messages'][0]['content']
        if 'tools' in body:
            message = {'tool_calls': [{'type': 'function', 'function': {'name': 'record',
                        'arguments': '{"value":42}'}}]}
        elif 'retrieval code' in prompt:
            message = {'content': re.search('code is ([0-9a-f]+)', prompt)[1]}
        else:
            message = {'content': 'OK'}
        return io.BytesIO(json.dumps({'choices': [{'message': message}]}).encode())

    monkeypatch.setattr(verify.urllib.request, 'urlopen', respond)
    metrics = tmp_path / 'metrics.json'
    metrics.write_text(json.dumps(GOOD))
    for flags, rc in [([], 6), (['--smoke-only'], 0), (['--metrics', str(metrics)], 0)]:
        monkeypatch.setattr(sys, 'argv', ['verify', '--endpoint', 'https://example.invalid/v1',
                                         '--model', 'test', *flags])
        assert verify.main() == rc
        report = json.loads(capsys.readouterr().out)
        assert report['checks']['short'] and report['checks']['needle_recall']
        assert report['checks']['tool_call_json']


@pytest.mark.parametrize('gate_rc', [0, 1])
def test_strict_gate(tmp_path, monkeypatch, capsys, gate_rc):
    path = tmp_path / 'results.json'
    path.write_text(json.dumps(GOOD))
    monkeypatch.setattr(sys, 'argv', ['verify', '--input', str(path), '--hsaco', 'kernel.hsaco'])

    def run(cmd, **kwargs):
        assert Path(cmd[1]).name == 'vj_strict_gate.py' and cmd[2:] == ['kernel.hsaco']
        return subprocess.CompletedProcess(cmd, gate_rc)

    monkeypatch.setattr(verify.subprocess, 'run', run)
    assert verify.main() == (6 if gate_rc else 0)
    report = json.loads(capsys.readouterr().out)
    assert report['checks']['vj_strict_gate'] is (gate_rc == 0)


def test_broken_response(monkeypatch, capsys):
    def incomplete(*args, **kwargs):
        raise verify.http.client.IncompleteRead(b'')

    monkeypatch.setattr(verify.urllib.request, 'urlopen', incomplete)
    monkeypatch.setattr(sys, 'argv', ['verify', '--endpoint', 'https://example.invalid',
                                     '--model', 'test', '--smoke-only'])
    assert verify.main() == 6
    assert json.loads(capsys.readouterr().out)['status'] == 'FAIL'


def test_profiles():
    profiles = json.loads((REPO / 'engines' / 'vegajet_profiles.json').read_text())
    expected = {'coding-single': 1, 'swarm-10': 10, 'swarm-30': 30, 'long-1m': 1, 'turbo-swarm': 10}
    assert profiles.keys() == expected.keys()
    for name, p in profiles.items():
        assert set(p) == set('ctx chats reasoning_effort max_thinking_tokens temperature top_p min_p turbo park_gb'.split())
        assert p['chats'] == expected[name] and p['ctx'] % 1024 == 0
        assert 0 < p['max_thinking_tokens'] < p['ctx'] and p['park_gb'] >= 0
        assert p['reasoning_effort'] in ('low', 'medium', 'high')
        assert p['turbo'] is (name == 'turbo-swarm')
        assert 0 <= p['min_p'] <= p['top_p'] <= 1 and 0 <= p['temperature'] <= 2
    assert profiles['long-1m']['ctx'] == 1048576
