# SPDX-License-Identifier: AGPL-3.0-only
import io
import json
import os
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


def split_fixture(root, *, index=1, total=2, count=2, name='output.weight', arch=None):
    paths = [root / f'model-{i:05d}-of-00002.gguf' for i in (1, 2)]
    for i, path in enumerate(paths):
        fields = {'split.no': index if i else 0, 'split.count': count if i else 2,
                  'split.tensors.count': total if i else 2}
        if not i:
            fields.update({'general.architecture': 'demo', 'demo.block_count': 3,
                           'demo.embedding_length': 1024, 'demo.context_length': 262144,
                           'demo.attention.head_count': [8, 0, 16],
                           'demo.attention.head_count_kv': [4, 0, 2]})
        elif arch:
            fields['general.architecture'] = arch
        blob = struct.pack('<4sIQQ', b'GGUF', 3, 1, len(fields))
        for k, v in fields.items():
            blob += string(k)
            if isinstance(v, str):
                blob += struct.pack('<I', 8) + string(v)
            elif isinstance(v, list):
                blob += struct.pack('<IIQ3I', 9, 4, len(v), *v)
            else:
                blob += struct.pack('<II', 4, v)
        blob += string(name if i else 'token_embd.weight') + struct.pack('<IQIQ', 1, 8, 0, 0)
        path.write_bytes(blob + bytes(-len(blob) % 32 + 32))
    return paths


def test_split_order_and_hybrid_heads(tmp_path):
    paths = split_fixture(tmp_path)
    results = [cli('vegajet_onboard.py', 'plan', p, '--json') for p in paths]
    assert results[0] == results[1]
    report = results[0]
    assert report['weight_bytes'] == report['disk_bytes'] == sum(p.stat().st_size for p in paths)
    assert report['tensor_count'] == 2
    assert report['kv_bytes_per_token_per_card'] == (2 * 256 + 128) * 3 // 4
    cli('vegajet_onboard.py', 'onboard', paths[1], '--json', '--out-dir', tmp_path, '--name', 'demo')
    entry = json.loads((tmp_path / 'engine_entry.json').read_text())['demo']
    assert entry['gguf_shards'] == [p.name for p in paths]
    meta, shards = onboard.load_gguf(paths[0])
    with pytest.raises(ValueError, match='complete split'):
        onboard.plan_vram(meta, paths[0].stat().st_size)
    meta['demo.attention.head_count_kv'] = [4, 2]
    with pytest.raises(ValueError, match='per-layer'):
        onboard.plan_vram(meta, report['disk_bytes'], shards=shards)


@pytest.mark.parametrize('bad,reason', [({'index': 0}, 'split.no'), ({'count': 3}, 'split.count'),
    ({'total': 3}, 'split.tensors.count'), ({'name': 'token_embd.weight'}, 'duplicate tensor'),
    ({'arch': 'different'}, 'architecture'), ('missing', 'No such file'), ('short', 'truncated'),
    ('duplicate', 'split.no'), ('wrong_total', 'aggregate tensor count')])
def test_bad_split_no_profile(tmp_path, bad, reason):
    first, last = split_fixture(tmp_path, **(bad if isinstance(bad, dict) else {}))
    if bad == 'missing':
        last.unlink()
    elif bad == 'short':
        last.write_bytes(last.read_bytes()[:-1])
    elif bad == 'duplicate':
        last.write_bytes(first.read_bytes())
    elif bad == 'wrong_total':
        key = string('split.tensors.count')
        for p in (first, last):
            p.write_bytes(p.read_bytes().replace(key + struct.pack('<II', 4, 2), key + struct.pack('<II', 4, 3)))
    out = tmp_path / 'out'
    for args in (['plan', first], ['onboard', first, '--name', 'demo', '--out-dir', out]):
        proc = subprocess.run([REPO / 'vegajet-run', *args], capture_output=True, text=True)
        assert proc.returncode == 2 and reason in proc.stderr, proc.stderr
    assert not out.exists()


def test_hy41_cache_records():
    short = onboard.hy_cache(262144, 'q8')
    assert short == dict(record_bytes=2376, index_tiles=53590, replicated_packed_bytes=1853964288,
                         index_bytes=421862400, local_bytes=64269312, private_bytes=2340096000)
    deep = onboard.hy_cache(1048576, 'q5')
    assert deep['record_bytes'] == 1608 and deep['private_bytes'] == 6050482176
    assert onboard.hy_cache(190464, 'q8')['index_tiles'] == 47616
    assert onboard.hy_cache(190476, 'q8')['index_tiles'] == 47617
    assert onboard.hy_cache(190480, 'q8')['index_tiles'] == 47618


@pytest.mark.skipif(not os.environ.get('VJ_HY41_TEST_GGUF'), reason='optional real IQ3_S split GGUF')
def test_hy41_unified_real(tmp_path):
    path = Path(os.environ['VJ_HY41_TEST_GGUF'])

    def run(*args):
        proc = subprocess.run([REPO / 'vegajet-run', *args, '--json'], text=True, capture_output=True, check=True)
        return json.loads(proc.stdout)

    report = run('plan', path, '--slots', '1', '--ctx', '262144')
    assert report['family'] == 'hy41/engram' and report['tensor_count'] == 1380
    assert report['weight_bytes'] + report['host_engram_shard_bytes'] == report['disk_bytes']
    assert report['host_engram_bytes'] == 35640346464
    assert report['requested']['arena_bytes_per_rank'] == [28554136576, 28487334144, 28455893248]
    assert report['single']['arena_bytes_per_rank'] == [32010937344, 31944134912, 31912694016]
    assert report['single']['spare_bytes_per_card'] == 46128128
    assert report['swarm']['2']['memory_fits'] and not report['swarm']['2']['feasible']
    assert not report['swarm']['4']['memory_fits']
    assert report['swarm']['4']['kv_format'] == 'q8'
    for ctx in (1024, 262145, 1048704):
        assert not run('plan', path, '--ctx', str(ctx))['requested']['feasible']
    entry_report = run('onboard', path, '--name', 'demo', '--out-dir', tmp_path)
    entry = json.loads((tmp_path / 'engine_entry.json').read_text())['demo']
    assert entry['active_slots'] == entry['max_chats'] == 1
    assert entry['ctx_per_slot'] == entry['max_ctx'] == 1048576
    assert entry['disk_gb'] == 108 and entry_report['kv_format'] == 'q5'
    assert entry['gguf_shards'] == [s['name'] for s in report['shards']]


GOOD = dict(token_matches=640, token_total=640, mean_kl=0, needle_hits=3,
            needle_total=3, tool_call_json='{"value":42}')


@pytest.mark.parametrize('change,failed', [({}, None), ({'token_matches': 600}, 'token_parity'),
    ({'token_matches': 630, 'mean_kl': .001}, None), ({'token_matches': 629}, 'token_parity'),
    ({'tool_call_json': {'value': 42.0}}, 'tool_call_json'),
    ({'tool_call_json': {'function': {'name': 'other', 'arguments': {'value': 42}}}}, 'tool_call_json'),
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
    metrics.write_text(json.dumps(dict(GOOD, model='test')))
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
    for name, ctx in [('hy41-long-256k', 262144), ('hy41-long-512k', 524288), ('hy41-long-1m', 1048576)]:
        p = profiles.pop(name)
        assert p['ctx'] == ctx and p['chats'] == 1 and p['temperature'] == 0
        assert p['reasoning_effort'] == 'high' and 'max_thinking_tokens' not in p
    assert profiles.keys() == expected.keys()
    for name, p in profiles.items():
        assert set(p) == set('ctx chats reasoning_effort max_thinking_tokens temperature top_p min_p turbo park_gb'.split())
        assert p['chats'] == expected[name] and p['ctx'] % 1024 == 0
        assert 0 < p['max_thinking_tokens'] < p['ctx'] and p['park_gb'] >= 0
        assert p['reasoning_effort'] in ('low', 'medium', 'high')
        assert p['turbo'] is (name == 'turbo-swarm')
        assert 0 <= p['min_p'] <= p['top_p'] <= 1 and 0 <= p['temperature'] <= 2
    assert profiles['long-1m']['ctx'] == 1048576
