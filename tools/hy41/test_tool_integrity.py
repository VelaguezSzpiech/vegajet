#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Run with HY41_TEST_TOKENIZER=/path/to/tokenizer.json python3 -B test_tool_integrity.py.

CPU-only. The HTTP tests run the real handler and parser with a pipe protocol
fixture, never the native engine. The fixture cannot execute any tool.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

from hy41_text import Chat, Parser, Tokenizer, TemplateTokenCache, ToolError, ToolPolicy, strict_json

HERE = Path(__file__).resolve().parent
TOKENIZER = Path(os.environ.get('HY41_TEST_TOKENIZER', HERE / 'tokenizer.json'))
READ = {'type': 'function', 'function': {'name': 'read', 'parameters': {
    'type': 'object', 'properties': {'path': {'type': 'string'}},
    'required': ['path'], 'additionalProperties': False}}}
BATCH = {'type': 'function', 'function': {'name': 'batch', 'parameters': {
    'type': 'object', 'additionalProperties': False, 'required': ['data', 'ok'],
    '$defs': {'item': {'type': 'integer', 'minimum': 1, 'maximum': 5}},
    'properties': {'data': {'type': 'object', 'required': ['idx'], 'additionalProperties': False,
                            'properties': {'idx': {'type': 'array', 'minItems': 1, 'uniqueItems': True,
                                                   'items': {'$ref': '#/$defs/item'}}}},
                   'ok': {'type': 'boolean'}}}}}
NAMED = {'type': 'function', 'function': {'name': 'read'}}


def wrap(*calls):
    return '<tool_calls:opensource>' + ''.join(calls) + '</tool_calls:opensource>'


def call(name='read', *pairs):
    return ('<tool_call:opensource>' + name + ''.join(
        f'<arg_key:opensource>{k}</arg_key:opensource><arg_value:opensource>{v}</arg_value:opensource>'
        for k, v in pairs) + '</tool_call:opensource>')


def read(path='file'):
    return call('read', ('path', path))


def setUpModule():
    global tok, contract
    if not TOKENIZER.is_file():
        raise unittest.SkipTest('set HY41_TEST_TOKENIZER or stage tokenizer.json')
    tok = Tokenizer(TOKENIZER)
    contract = ToolPolicy([READ, BATCH], 'required')


class ParserTests(unittest.TestCase):
    def parse(self, text, policy=None, reason='stop'):
        parser = Parser(tok, False, policy or contract)
        for t in (tok.encode(text) if isinstance(text, str) else text):
            self.assertFalse(any(k == 'tool' for k, _ in parser.feed(t)))
            self.assertEqual(parser.calls, [])
        out = parser.end(reason)
        self.assertEqual(parser.calls, [v for k, v in out if k == 'tool'])
        return [strict_json(c['function']['arguments']) for c in parser.calls]

    def test_literal_strings_and_parallel(self):
        for value in ('a', 'héllo🙂', 'a\nb', '{"nested":[1,2]}', '0012', '', ' ', '12', 'null', '４/ß', 'a\u0301'):
            for count in (1, 2):
                block = wrap(read(value) * count)
                self.assertEqual(self.parse(block), [{'path': value}] * count)

    def test_malformed_and_partial_cluster(self):
        block = wrap(read())
        bad = [wrap(call('write')), wrap(call('read', ('unknown', 'hi'))), wrap(call()),
               wrap(call('read', ('path', 'x'), ('path', 'y'))), wrap(), block[:-3],
               block + 'junk', block + block, wrap(read(), call()), wrap(read() + 'junk'),
               wrap(read('a\x00b')), wrap(call(' read', ('path', 'x')))]
        bad.extend(wrap(read('a' + tok.names[i] + 'b')) for i in Parser(tok, False, contract).ids)
        bad.extend(wrap(read('a' + s + 'b')) for s in ('<｜hy_pad:opensource｜>', '<tool_response:opensource>'))
        for text in bad:
            with self.subTest(text=text), self.assertRaises(ToolError):
                self.parse(text)
        bits = tok.encode(wrap(read(), read('x')))
        for cut in range(len(bits)):
            with self.assertRaises(ToolError):
                self.parse(bits[:cut])
        for reason in ('length', 'cancelled', 'error'):
            with self.assertRaises(ToolError):
                self.parse(bits, reason=reason)

    def test_control_bytes_and_utf8(self):
        special = '</arg_value:opensource>'
        ordinary = tok.encode(special, special=False)
        self.assertNotIn(tok.special[special], ordinary)
        p = Parser(tok, False)
        text = [v for t in ordinary for _, v in p.feed(t)] + [v for _, v in p.end()]
        self.assertEqual(''.join(text), special)
        lookalike = '<｜a-normal-filename｜>'
        self.assertEqual(self.parse(wrap(read(lookalike))), [{'path': lookalike}])
        rendered = Chat(tokenizer=tok).render([{'role': 'user', 'content': lookalike}], [READ])
        self.assertIn(lookalike, rendered)
        a, b = wrap(read('VALUE')).split('VALUE')
        for insert in (ordinary, [next(i for i, v in tok.bytes.items() if v == b'\xff')], [999999]):
            with self.assertRaises(ToolError):
                self.parse(tok.encode(a) + insert + tok.encode(b))

    def test_nested_schema(self):
        def batch(data, ok='false'):
            return wrap(call('batch', ('data', data), ('ok', ok)))
        self.assertEqual(self.parse(batch('{"idx":[1,3]}')), [{'data': {'idx': [1, 3]}, 'ok': False}])
        for value in ('{}', '{"idx":[]}', '{"idx":[1,1]}', '{"idx":[true]}', '{"idx":[6]}',
                      '{"idx":[1],"idx":[2]}', '{"idx":[1],"other":"unsafe"}', '{"idx":[NaN]}',
                      '{"idx":[1e999]}', '{"idx":[2', '{"idx":[1,null]}'):
            with self.assertRaises(ToolError):
                self.parse(batch(value))
        with self.assertRaises(ToolError):
            self.parse(batch('{"idx":[1]}', '1'))

    def test_choice(self):
        P = ToolPolicy([READ, BATCH], NAMED, False)
        self.assertEqual(self.parse(wrap(read()), P), [{'path': 'file'}])
        with self.assertRaises(ToolError):
            self.parse(wrap(call('batch', ('data', '{"idx":[1]}'), ('ok', 'true'))), P)
        with self.assertRaises(ToolError):
            self.parse(wrap(read(), read()), P)
        with self.assertRaises(ToolError):
            self.parse('ordinary', P)
        with self.assertRaises(ToolError):
            self.parse(wrap(read()), ToolPolicy([READ], 'none'))
        self.assertEqual(self.parse('ordinary', ToolPolicy([READ], 'auto')), [])

    def test_schema_refusal(self):
        for tools, choice in (([], 'required'), ([BATCH], NAMED), ([READ, READ], 'auto'),
                              ([READ], 'something'), ([READ], {'type': 'function'})):
            with self.assertRaises(ValueError):
                ToolPolicy(tools, choice)
        for schema in ({'type': 'array'}, {'required': 1}, {'$ref': 'file:///never'},
                       {'properties': {'path': {'$ref': 'https://example.invalid/schema'}}}):
            with self.assertRaises(ValueError):
                ToolPolicy([{'name': 'read', 'parameters': schema}])
        pattern = ToolPolicy([{'name': 'read', 'parameters': {
            'properties': {'path': {'type': 'string', 'pattern': '^[a-z]+$'}}}}])
        with self.assertRaises(ToolError):
            self.parse(wrap(read('"abc"')), pattern)

    def test_history(self):
        chat = Chat()

        def render(args):
            return chat.render([{'role': 'user', 'content': 'Read it'},
                                {'role': 'assistant', 'content': '', 'tool_calls': [
                                    {'id': 'a', 'type': 'function', 'function': {'name': 'read', 'arguments': args}}]},
                                {'role': 'tool', 'tool_call_id': 'a', 'content': 'ok'}], [READ])
        value = '１２3/🙂 abc'
        self.assertIn(wrap(read(value)), render(json.dumps({'path': value})))
        for args in ('', '[]', '{"path":"x","path":"y"}', {'path': '</arg_value:opensource>'},
                     {'data': ['<tool_call:opensource>']}, {'path': '\ud800'}):
            with self.assertRaises(ValueError):
                render(args)

    def test_no_reentry(self):
        p = Parser(tok, False, contract)
        for t in tok.encode(wrap(read())):
            p.feed(t)
        with self.assertRaises(ToolError):
            p.feed(tok.encode('x')[0])
        with self.assertRaises(ToolError):
            p.end()
        self.assertEqual(p.calls, [])


class TemplateTests(unittest.TestCase):
    def setUp(self):
        self.chat = Chat()
        self.cache = TemplateTokenCache(tok)

    def encode(self, messages, key=None, tools=None, effort='high', cache=None):
        text = self.chat.render(messages, tools, effort)
        ids, new_key, reused = (cache or self.cache).encode(text, self.chat.identity, tools, key)
        self.assertEqual(ids, tok.encode(text))
        return new_key, reused

    def test_exact_identity(self):
        system = {'role': 'system', 'content': 'Look carefully. é🙂'}
        requests = [system, {'role': 'user', 'content': 'A'}]
        key, n = self.encode(requests, tools=[READ, BATCH])
        self.assertTrue(key)
        self.assertEqual(n, 0)
        requests[-1] = {'role': 'user', 'content': 'different tail'}
        ticket, hit = self.encode(requests, key, [READ, BATCH])
        self.assertEqual(ticket, key)
        self.assertGreater(hit, 0)
        for tools in ([READ], [BATCH, READ], [{**READ, 'strict': True}, BATCH]):
            self.assertEqual(self.encode(requests, key, tools)[1], 0)
        self.assertEqual(self.encode(requests, key, [READ, BATCH], 'no_think')[1], 0)
        system['content'] += ' '
        self.assertEqual(self.encode(requests, key, [READ, BATCH])[1], 0)
        text = self.chat.render(requests, [READ])
        _, key, _ = self.cache.encode(text, self.chat.identity, [READ])
        self.assertEqual(self.cache.encode(text, b'replaced', [READ], key)[2], 0)
        self.assertEqual(self.cache.encode(text, self.chat.identity, [READ], 'invented')[2], 0)
        self.assertEqual(self.cache.encode(text, self.chat.identity, [READ])[2], 0)

    def test_exact_at_boundary(self):
        header = TemplateTokenCache.START + 'prefix words' + TemplateTokenCache.END
        source, key, _ = self.cache.encode(header, b'identity', None)
        source[0] = 0
        for tail in ('', ' hello', 's', '  ', '🚀', '\u0301', '\nif foo:', TemplateTokenCache.END):
            ids, ticket, count = self.cache.encode(header + tail, b'identity', None, key)
            self.assertEqual(tok.encode(header + tail), ids)
            self.assertEqual(ticket, key)
            self.assertEqual(count, len(source))
        for text in ('unrendered', header[:-1], header[1:]):
            self.assertEqual(self.cache.encode(text, b'identity', None, key), (tok.encode(text), None, 0))

    def test_eviction(self):
        cache = TemplateTokenCache(tok, max_entries=2)
        m = [{'role': 'user', 'content': 'x'}]
        a, _ = self.encode(m, cache=cache)
        b, _ = self.encode(m, cache=cache)
        self.assertNotEqual(a, b)
        self.assertGreater(self.encode(m, a, cache=cache)[1], 0)
        self.encode(m, cache=cache)
        self.assertEqual(self.encode(m, b, cache=cache)[1], 0)
        self.assertEqual(len(cache.entries), 2)
        cache = TemplateTokenCache(tok, max_bytes=1)
        self.assertEqual(self.encode(m, cache=cache), (None, 0))
        self.assertEqual(cache.bytes, 0)
        cache = TemplateTokenCache(tok, max_bytes=400)
        for _ in range(10):
            self.encode(m, cache=cache)
            self.assertLessEqual(cache.bytes, cache.max_bytes)
        self.assertEqual(len(cache.entries), 1)

    def test_threaded_isolation(self):
        cache = TemplateTokenCache(tok, max_entries=10)
        seeds = []
        for lane in range(4):
            m = [{'role': 'system', 'content': str(lane)}, {'role': 'user', 'content': 'begin'}]
            seeds.append((m, self.encode(m, cache=cache)[0]))

        def check(lane):
            m, ticket = seeds[lane]
            for i in range(20):
                m[1]['content'] = f'private {lane}:{i}'
                self.assertGreater(self.encode(m, ticket, cache=cache)[1], 0)

        with ThreadPoolExecutor(4) as lanes:
            list(lanes.map(check, range(4)))
        for lane in range(4):
            self.assertEqual(self.encode(seeds[lane][0], seeds[lane-1][1], cache=cache)[1], 0)


def pipe_fixture():
    """Replay scripted TOK/END frames. A 'wait' record delays END until STOP."""
    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
    root = Path(os.environ['HY41_PIPE_FIXTURE'])
    ci, eo = map(int, sys.argv[sys.argv.index('--serve') + 1].split(':'))
    source = os.fdopen(ci)
    sink = os.fdopen(eo, 'w', buffering=1)
    ctx = int(sys.argv[sys.argv.index('--context') + 1])
    print('READY', ctx, file=sink)
    seq = 0
    for line in source:
        w = line.split()
        if w[0] == 'STOP':
            continue
        if w[0] != 'GEN':
            raise RuntimeError('invalid test protocol request')
        entry = json.loads((root / str(seq)).read_text())
        name = w[1]
        data = hashlib.sha256(' '.join(w[6:6 + int(w[5])]).encode()).hexdigest()
        (root / f'gen-{seq}').write_text(f'{name} {w[2]} {w[5]} {data}')
        print('START', name, 0, 0, 'miss', file=sink)
        ids = entry['ids']
        width = entry['width']
        for pos in range(0, len(ids), width):
            print('TOK', name, *ids[pos:pos + width], file=sink)
        status = entry['status']
        if status == 'wait':
            stop = source.readline().strip()
            (root / f'stop-{seq}').write_text(stop)
            status = 'cancelled'
        print('END', name, status, 0, 0, 0, 0, file=sink)
        seq += 1


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        for f in ('hy41_serve.py', 'hy41_text.py', 'chat_template.jinja', 'page.html'):
            shutil.copyfile(HERE / f, cls.root / f)
        (cls.root / 'tokenizer.json').symlink_to(TOKENIZER.resolve())
        (cls.root / 'arm.txt').write_text('protocol-fixture')
        engine = cls.root / 'pipe_fixture.py'
        shutil.copyfile(__file__, engine)
        engine.chmod(0o700)
        cls.seq = 0
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            cls.port = sock.getsockname()[1]
        cls.command = [sys.executable, '-B', str(cls.root / 'hy41_serve.py'), '--engine', str(engine),
                       '--port', str(cls.port), '--ctx', '4096']
        cls.env = dict(os.environ, HY41_PIPE_FIXTURE=str(cls.root))
        cls.log = (cls.root / 'launcher.log').open('w')
        cls.addClassCleanup(cls.log.close)
        cls.proc = subprocess.Popen(cls.command + ['--stock'], cwd=cls.root, env=cls.env,
                                    stdout=cls.log, stderr=subprocess.STDOUT)
        cls.addClassCleanup(cls.stop)
        cls.wait_for(cls.live)

    @classmethod
    def stop(cls):
        if cls.proc.poll() is None:
            cls.proc.terminate()
            try:
                cls.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                cls.proc.kill()
                cls.proc.wait()
                raise

    @classmethod
    def wait_for(cls, condition):
        until = time.monotonic() + 10
        while time.monotonic() < until and cls.proc.poll() is None:
            if condition():
                return
            time.sleep(.025)
        raise AssertionError('pipe fixture timeout\n' + (cls.root / 'launcher.log').read_text())

    @classmethod
    def live(cls):
        conn = http.client.HTTPConnection('127.0.0.1', cls.port, timeout=1)
        try:
            conn.request('GET', '/health')
            r = conn.getresponse()
            r.read()
            return r.status == 200
        except OSError:
            return False
        finally:
            conn.close()

    @classmethod
    def queue(cls, text, status='stop', width=1):
        ids = tok.encode(text) if isinstance(text, str) else text
        seq = cls.seq
        (cls.root / str(seq)).write_text(json.dumps({'ids': ids, 'status': status, 'width': width}))
        cls.seq += 1
        return seq

    def request(self, raw=None, url='/v1/chat/completions', headers=None, **opts):
        body = {'messages': [{'role': 'user', 'content': 'read'}], 'reasoning_effort': 'no_think',
                'tool_choice': 'required', 'tools': [READ], 'max_tokens': 512, **opts}
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        try:
            conn.request('POST', url, raw or json.dumps(body), headers or {})
            res = conn.getresponse()
            self.key = res.getheader('X-VJ-Template-Key')
            data = res.read()
            if res.getheader('Content-Type') == 'text/event-stream':
                rows = [s[6:] for s in data.splitlines() if s.startswith(b'data: ')]
                self.assertEqual(rows.pop(), b'[DONE]')
                return res.status, [json.loads(row) for row in rows]
            return res.status, json.loads(data)
        finally:
            conn.close()

    def test_history_modes(self):
        # The native preserved_thinking=false still keeps the latest
        # assistant reasoning after the last user message.
        before, after = 'OLD_REASONING_🔒', 'LAST_TOOL_REASONING_🛠'
        messages = [{'role': 'user', 'content': 'first'},
                    {'role': 'assistant', 'content': 'one', 'reasoning': before},
                    {'role': 'user', 'content': 'read'},
                    {'role': 'assistant', 'content': '', 'reasoning_content': after, 'tool_calls': [
                        {'id': 'a', 'type': 'function', 'function': {'name': 'read', 'arguments': {'path': 'x'}}}]},
                    {'role': 'tool', 'tool_call_id': 'a', 'content': 'result'}]
        chat = Chat()
        prior = json.dumps(messages)
        no_history = [{k: v for k, v in msg.items() if k not in ('reasoning', 'reasoning_content')}
                      for msg in messages]
        inputs = [
            ({'reasoning_history': 'preserve'}, chat.render(messages, [READ], preserved_thinking=True)),
            ({'reasoning_history': 'strip'}, chat.render(no_history, [READ])),
            ({'chat_template_kwargs': {'preserved_thinking': False}},
             chat.render(messages, [READ], preserved_thinking=False)),
            ({}, chat.render(messages, [READ])),
        ]
        self.assertIn(before, inputs[0][1])
        self.assertIn(after, inputs[0][1])
        self.assertNotIn(before, inputs[1][1])
        self.assertNotIn(after, inputs[1][1])
        self.assertNotIn(before, inputs[2][1])
        self.assertIn(after, inputs[2][1])
        headers = {}
        for flags, expected in inputs:
            seq = self.queue('</think:opensource>' + wrap(read()))
            code, result = self.request(messages=messages, reasoning_effort='high', prefix_cache='off',
                                        template_cache=True, headers=headers, **flags)
            self.assertEqual(code, 200)
            ids = tok.encode(expected)
            digest = hashlib.sha256(' '.join(map(str, ids)).encode()).hexdigest()
            self.assertEqual((self.root / f'gen-{seq}').read_text().split()[3], digest)
            self.assertEqual(result['usage']['prompt_tokens'], len(ids))
            if 'reasoning_history' in flags:
                self.assertEqual(result['timings']['rendered_prompt_bytes'], len(expected.encode()))
            self.assertNotIn(before, json.dumps(result, ensure_ascii=False))
            self.assertNotIn(after, json.dumps(result, ensure_ascii=False))
            if headers:
                self.assertGreater(result['timings']['template_tokens_reused'], 0)
            headers['X-VJ-Template-Key'] = self.key
        self.assertEqual(prior, json.dumps(messages))
        self.assertNotIn(before, (self.root / 'launcher.log').read_text())
        self.assertNotIn(after, (self.root / 'launcher.log').read_text())
        for opts in ({'reasoning_history': 'bogus'}, {'reasoning_history': 'preserve'},
                     {'reasoning_history': 'strip', 'chat_template_kwargs': {'preserved_thinking': True}},
                     {'chat_template_kwargs': {'preserved_thinking': 'yes'}}):
            self.assertEqual(self.request(messages=messages, **opts)[0], 400)

    def test_retry_strips_history(self):
        messages = [{'role': 'user', 'content': 'read'},
                    {'role': 'assistant', 'content': 'one', 'reasoning_content': 'PRIVATE_HELD_OUT'}]
        self.queue('DISCARDED_REASONING</think:opensource>' + wrap(call()))
        seq = self.queue('</think:opensource>' + wrap(read()))
        code, result = self.request(stream=True, messages=messages, reasoning_effort='high',
                                    reasoning_history='strip', tool_retries=1, prefix_cache='off')
        self.assertEqual(code, 200)
        clean = [{'role': 'user', 'content': 'read'}, {'role': 'assistant', 'content': 'one'}]
        reminder = {'role': 'user', 'content': 'Retry the previous request. Use the complete tool call syntax with only the declared functions and their exact argument schemas.'}
        ids = tok.encode(Chat().render(clean + [reminder], [READ], preserved_thinking=False))
        digest = hashlib.sha256(' '.join(map(str, ids)).encode()).hexdigest()
        self.assertEqual((self.root / f'gen-{seq}').read_text().split()[3], digest)
        self.assertNotIn('PRIVATE_HELD_OUT', json.dumps(result))
        self.assertNotIn('DISCARDED_REASONING', json.dumps(result))

    def test_cancel_history(self):
        seq = self.queue('</think:opensource>' + wrap(read()), 'wait')
        private = 'SENSITIVE-CANCELLED-HISTORY'
        messages = [{'role': 'user', 'content': 'one'}, {'role': 'assistant', 'content': 'two',
                     'reasoning_content': private}, {'role': 'user', 'content': 'three'}]
        body = {'messages': messages, 'reasoning_history': 'preserve', 'reasoning_effort': 'high',
                'tools': [READ], 'stream': True, 'template_cache': True, 'prefix_cache': 'off'}
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        conn.request('POST', '/v1/chat/completions', json.dumps(body))
        response = conn.getresponse()
        key = response.getheader('X-VJ-Template-Key')
        self.wait_for(lambda: (self.root / f'gen-{seq}').exists())
        response.close()
        conn.close()
        self.wait_for((self.root / f'stop-{seq}').exists)
        next_seq = self.queue('</think:opensource>' + wrap(read()))
        code, result = self.request(messages=messages, reasoning_history='strip', reasoning_effort='high',
                                    template_cache=True, headers={'X-VJ-Template-Key': key}, prefix_cache='off')
        self.assertEqual(code, 200)
        del messages[1]['reasoning_content']
        ids = tok.encode(Chat().render(messages, [READ], preserved_thinking=False))
        digest = hashlib.sha256(' '.join(map(str, ids)).encode()).hexdigest()
        self.assertEqual((self.root / f'gen-{next_seq}').read_text().split()[3], digest)
        self.assertNotIn(private, json.dumps(result))
        self.assertNotIn(private, (self.root / 'launcher.log').read_text())

    def test_template_header(self):
        self.queue(wrap(read()))
        _, result = self.request(template_cache=True)
        self.assertEqual(result['timings']['template_tokens_reused'], 0)
        self.assertTrue(self.key)
        key = self.key
        self.queue(wrap(read()))
        _, rows = self.request(template_cache=True, headers={'X-VJ-Template-Key': key}, stream=True)
        self.assertGreater(rows[-1]['timings']['template_tokens_reused'], 0)
        self.assertEqual(self.key, key)
        self.assertNotIn(key, json.dumps(rows))
        self.queue(wrap(read()))
        _, result = self.request(template_cache=True, cache_session='other')
        self.assertNotEqual(self.key, key)
        self.assertEqual(result['timings']['template_tokens_reused'], 0)
        self.queue(wrap(read()))
        _, result = self.request(headers={'X-VJ-Template-Key': key})
        self.assertIsNone(self.key)
        self.assertNotIn('template_tokens_reused', result['timings'])

    def test_server_valid(self):
        for width in (1, 2, 4, 16, 200):
            self.queue(wrap(read('😀/一'), read('42')), width=width)
            status, frames = self.request(stream=True)
            self.assertEqual(status, 200)
            called = [f['choices'][0] for f in frames if 'tool_calls' in f['choices'][0]['delta']]
            self.assertEqual(len(called), 1)
            self.assertEqual(called[0]['finish_reason'], 'tool_calls')
            calls = called[0]['delta']['tool_calls']
            self.assertEqual([c['index'] for c in calls], [0, 1])
            self.assertNotEqual(calls[0]['id'], calls[1]['id'])
            self.assertEqual([json.loads(c['function']['arguments'])['path'] for c in calls], ['😀/一', '42'])
        self.queue(wrap(read()))
        status, result = self.request(tool_choice=NAMED)
        self.assertEqual(status, 200)
        self.assertEqual(result['choices'][0]['finish_reason'], 'tool_calls')

    def test_server_invalid(self):
        for text, status in ((wrap(read(), call()), 'stop'), (wrap(read()), 'cancelled'),
                             (wrap(read()) + 'extra', 'stop'), (wrap(read()), 'length'),
                             (wrap(read()), 'error'), ('ordinary answer', 'stop')):
            self.queue(text, status)
            code, frames = self.request(stream=True)
            self.assertEqual(code, 200)
            self.assertFalse(any('tool_calls' in c['delta'] for f in frames for c in f.get('choices', [])))
            self.assertIn('error', frames[-1])
        self.queue(wrap(read()))
        code, result = self.request(tool_choice='none')
        self.assertEqual(code, 502)
        self.assertEqual(result['error']['type'], 'invalid_tool_output')

    def test_retry(self):
        bad = 'PRIVATE-ATTEMPT-' + wrap(read(), call())
        seq = self.queue(bad, width=200)
        self.queue(wrap(read('okay')))
        _, frames = self.request(stream=True, tool_retries=1)
        self.assertNotIn('PRIVATE-ATTEMPT', json.dumps(frames))
        self.assertEqual(frames[-1]['choices'][0]['finish_reason'], 'tool_calls')
        self.assertEqual(frames[-1]['timings']['tool_retries'], 1)
        first = (self.root / f'gen-{seq}').read_text().split()
        second = (self.root / f'gen-{seq+1}').read_text().split()
        self.assertLess(int(second[1]), int(first[1]))
        self.assertGreater(int(second[2]), int(first[2]))
        self.queue(wrap(call()))
        self.queue(wrap(call()))
        code, result = self.request(tool_retries=1)
        self.assertEqual(code, 502)
        self.assertIn('error', result)
        self.assertFalse((self.root / f'gen-{self.seq}').exists())

    def test_malformed_cancelled(self):
        self.queue(wrap(call()), status='cancelled')
        code, result = self.request(tool_retries=1)
        self.assertEqual(code, 502)
        self.assertEqual(result['error']['type'], 'engine_error')
        self.assertFalse((self.root / f'gen-{self.seq}').exists())

    def test_terminal_token(self):
        stop = tok.special['<｜hy_end:opensource｜>']
        valid = tok.encode(wrap(read()))
        self.queue(valid + [stop])
        self.assertEqual(self.request()[0], 200)
        for width in (1, 200):
            self.queue(valid + [stop, 1], width=width)
            code, result = self.request()
            self.assertEqual(code, 502)
            self.assertNotIn('choices', result)

    def test_no_retry_outside_budget(self):
        data = tok.encode(wrap(read()))[:-1]
        self.queue(data, 'length')
        code, result = self.request(tool_retries=1, max_tokens=len(data))
        self.assertEqual(code, 502)
        self.assertEqual(result['error']['type'], 'invalid_tool_output')
        self.assertFalse((self.root / f'gen-{self.seq}').exists())

    def test_overflow(self):
        self.queue(tok.encode('x'), status='length')
        prompt = [1] * 4095
        code, result = self.request(url='/v1/completions',
                                    raw=json.dumps({'prompt': prompt, 'max_tokens': 1}))
        self.assertEqual(code, 200)
        self.assertEqual(result['usage']['total_tokens'], 4096)
        code, _ = self.request(url='/v1/completions',
                               raw=json.dumps({'prompt': prompt, 'max_tokens': 2}))
        self.assertEqual(code, 400)
        self.assertFalse((self.root / f'gen-{self.seq}').exists())

    def test_concurrent_http_clients(self):
        # The fixture has one backend transaction. The burst checks queue
        # accounting and client isolation, never GPU concurrency.
        for size in (1, 2, 4, 8):
            for _ in range(size):
                self.queue(wrap(read('burst')))
            with ThreadPoolExecutor(size) as pool:
                results = list(pool.map(lambda _: self.request(), range(size)))
            calls = set()
            for code, result in results:
                self.assertEqual(code, 200)
                self.assertGreaterEqual(result['timings']['queue_ms'], 0)
                data = result['choices'][0]['message']['tool_calls']
                self.assertEqual(len(data), 1)
                self.assertEqual(json.loads(data[0]['function']['arguments']), {'path': 'burst'})
                calls.add(data[0]['id'])
            self.assertEqual(len(calls), size)

    def test_queued_disconnect(self):
        seq = self.queue(wrap(read()), 'wait')
        body = json.dumps({'messages': [{'role': 'user', 'content': 'read'}],
                           'reasoning_effort': 'no_think', 'tools': [READ], 'stream': True})

        def begin():
            conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
            conn.request('POST', '/v1/chat/completions', body)
            response = conn.getresponse()
            self.assertNotIn(b'tool_calls', response.readline())
            return response, conn

        def waiting():
            conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
            try:
                conn.request('GET', '/health')
                return json.loads(conn.getresponse().read())['waiting']
            finally:
                conn.close()

        active = begin()
        try:
            self.wait_for(lambda: (self.root / f'gen-{seq}').exists())
            queued = begin()
            try:
                self.wait_for(lambda: waiting() == 1)
            finally:
                for obj in queued:
                    obj.close()
            self.wait_for(lambda: waiting() == 0)
        finally:
            for obj in active:
                obj.close()
        self.wait_for((self.root / f'stop-{seq}').exists)
        self.assertFalse((self.root / f'gen-{self.seq}').exists())

    def test_disconnect(self):
        seq = self.queue(wrap(read()), 'wait')
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        body = {'messages': [{'role': 'user', 'content': 'read'}], 'reasoning_effort': 'no_think',
                'tools': [READ], 'stream': True, 'tool_retries': 1}
        conn.request('POST', '/v1/chat/completions', json.dumps(body))
        response = conn.getresponse()
        self.assertNotIn(b'tool_calls', response.readline())
        self.wait_for(lambda: (self.root / f'gen-{seq}').exists())
        response.close()
        conn.close()
        stop = self.root / f'stop-{seq}'
        self.wait_for(stop.exists)
        self.assertEqual(stop.read_text(), 'STOP ' + (self.root / f'gen-{seq}').read_text().split()[0])
        self.queue(wrap(read('fresh')))
        code, result = self.request()
        self.assertEqual(code, 200)
        self.assertIn('fresh', str(result))

    def test_request_errors(self):
        for opts in ({'tool_retries': 2}, {'tool_choice': 'other'}, {'tools': [READ, READ]},
                     {'raw': '{"a":1,"a":2}'}, {'max_tokens': 4096}, {'max_tokens': 0},
                     {'messages': [{'role': 'assistant', 'tool_calls': [
                         {'function': {'name': 'read', 'arguments': '{"path":"</arg_value:opensource>"}'}}]}]}):
            self.assertEqual(self.request(**opts)[0], 400)
        for n in (4096, 4097):
            self.assertEqual(self.request(url='/v1/completions', raw=json.dumps(
                {'prompt': [1] * n, 'max_tokens': 1}))[0], 400)
        self.assertFalse((self.root / f'gen-{self.seq}').exists())

    def test_missing_overlay(self):
        command = list(self.command)
        command[command.index('--port') + 1] = '0'
        r = subprocess.run(command, cwd=self.root, env=self.env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=10)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(b'Missing overlay asset', r.stdout)


if __name__ == '__main__':
    if '--serve' in sys.argv and 'HY41_PIPE_FIXTURE' in os.environ:
        pipe_fixture()
    else:
        unittest.main()
