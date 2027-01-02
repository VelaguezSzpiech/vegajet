#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU loopback tests for the actual HY41 Messages adapter + C++20 Spine bridge."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import test_tool_integrity as host
from hy41_text import Chat
from test_tool_integrity import READ, call, read, wrap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import test_serve_sse_contract as contract

MODEL = 'hy4.1-flash'
TOOL = dict(name='read', input_schema=READ['function']['parameters'])
BASE = dict(model=MODEL, max_tokens=512, messages=[dict(role='user', content='read')],
            thinking={'type': 'disabled'}, tools=[TOOL], tool_choice={'type': 'any'})
setUpModule = host.setUpModule


def build(path):
    existing = os.environ.get('HY41_TEST_BRIDGE')
    if existing:
        shutil.copyfile(existing, path)
        return
    root = HERE.parents[1]
    subprocess.run(['g++', '-std=c++20', '-O2', '-fPIC', '-shared', '-I' + str(root / 'include'),
                    str(HERE / 'chat_normalize.cpp'), str(root / 'core/spine/chat_format.cpp'),
                    '-o', str(path)], check=True, timeout=60)


class MessagesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f = host.HttpTests
        cls.addClassCleanup(f.doClassCleanups)
        f.setUpClass()
        cls.base = f'http://127.0.0.1:{f.port}'
        cls.fixture = f
        shutil.copyfile(HERE / 'hy41_messages.py', f.root / 'hy41_messages.py')
        # Verify that a missing library fails only this endpoint before model use.
        cls.absent = contract.http(cls.base, 'POST', '/v1/messages', BASE, timeout=5)
        build(f.root / 'chat_normalize.so')

    def request(self, data=None, url='/v1/messages', **options):
        body = {**(BASE if data is None else data), **options}
        status, headers, raw = contract.http(self.base, 'POST', url, body, timeout=10)
        if not contract.is_event_stream(headers):
            return status, json.loads(raw)
        events = []
        self.assertNotIn('[DONE]', raw)
        for block in contract.sse_blocks(raw):
            self.assertFalse(block['other'])
            event = json.loads(block['data'])
            self.assertEqual(event['type'], block['event'])
            events.append(event)
        return status, events

    def digest(self, seq):
        return (self.fixture.root / f'gen-{seq}').read_text().split()[3]

    def test_absent(self):
        status, _, text = self.absent
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(text)['type'], 'error')
        self.assertIn('bridge', text)

    def test_shared_wire_contract(self):
        for _ in range(5):
            self.fixture.queue('</think:opensource>Test sentence.')
        for _ in range(2):
            self.fixture.queue([host.tok.encode('x')[0]] * 2, 'length')
        self.assertEqual(contract.run_suite(self.base, 'HY41 adapter, scripted CPU engine pipe'), 0)

    def test_raw_and_chat_ids(self):
        expected = host.tok.encode('fresh')
        for data, url in ((dict(prompt='input'), '/v1/completions'),
                          (dict(messages=BASE['messages'], reasoning_effort='no_think'),
                           '/v1/chat/completions')):
            self.fixture.queue(expected)
            code, result = self.request(data, url, return_token_ids=True)
            self.assertEqual(code, 200)
            self.assertEqual(result['token_ids'], expected)
            self.assertIn('timings', result)
            self.assertEqual(result['usage']['completion_tokens'], len(expected))
        for opts in (None, [], {'include_usage': 1}, {'other': True}):
            code, _ = self.request(dict(messages=BASE['messages'], stream=True, stream_options=opts),
                                   '/v1/chat/completions')
            self.assertEqual(code, 400)

    def test_tool_roundtrip_both_protocols(self):
        path = '0012/é🧰/a\nb'
        first = self.fixture.queue(wrap(read(path), read('β')))
        code, result = self.request(system=[dict(type='text', text='sys')])
        self.assertEqual(code, 200)
        self.assertEqual(result['stop_reason'], 'tool_use')
        a, b = result['content']
        self.assertEqual(a['type'], 'tool_use')
        self.assertNotEqual(a['id'], b['id'])
        self.assertEqual(a['input'], {'path': path})
        self.assertEqual(b['input'], {'path': 'β'})
        self.assertEqual(a['name'], 'read')
        direct = self.fixture.queue(wrap(read(path), read('β')))
        code, chat = self.request(dict(model=MODEL, max_tokens=512, tools=[READ], tool_choice='required',
                                       reasoning_effort='no_think', messages=[
                                           dict(role='system', content='sys'), *BASE['messages']]),
                                  '/v1/chat/completions')
        self.assertEqual(code, 200)
        self.assertEqual(self.digest(first), self.digest(direct))
        oa = chat['choices'][0]['message']['tool_calls']
        self.assertEqual([json.loads(c['function']['arguments']) for c in oa], [a['input'], b['input']])
        for prev, new in zip(oa, (a, b)):
            prev['id'] = new['id']
        # Return results in the opposite order. The template associates by ID.
        history = [*BASE['messages'], dict(role='assistant', content=result['content']),
                   dict(role='user', content=[
                       dict(type='tool_result', tool_use_id=b['id'], content='bad', is_error=True),
                       dict(type='tool_result', tool_use_id=a['id'], content=[dict(type='text', text='ok')]),
                       dict(type='text', text='summarize')])]
        continued = self.fixture.queue('done')
        code, result = self.request(messages=history, tool_choice={'type': 'auto'})
        self.assertEqual(code, 200)
        self.assertEqual(result['content'], [{'type': 'text', 'text': 'done'}])
        self.assertEqual(result['stop_reason'], 'end_turn')
        expected = [*BASE['messages'], dict(role='assistant', content='', tool_calls=oa),
                    dict(role='tool', name='read', tool_call_id=b['id'], content='Error: bad'),
                    dict(role='tool', name='read', tool_call_id=a['id'], content='ok'),
                    dict(role='user', content='summarize')]
        ids = host.tok.encode(Chat().render(expected, [READ], 'no_think'))
        self.assertEqual(self.digest(continued), hashlib.sha256(' '.join(map(str, ids)).encode()).hexdigest())

    def test_stream_and_nonstream_thinking_tool(self):
        value = 'Καλημέρα' * 8 + '🙂'
        text = 'check</think:opensource>reading' + wrap(read(value))
        opts = dict(thinking={'type': 'enabled'}, tool_choice={'type': 'tool', 'name': 'read'})
        self.fixture.queue(text)
        code, result = self.request(**opts)
        self.assertEqual(code, 200)
        self.assertEqual([b['type'] for b in result['content']], ['thinking', 'text', 'tool_use'])
        self.fixture.queue(text, width=3)
        code, events = self.request(**opts, stream=True)
        self.assertEqual(code, 200)
        self.assertIsNone(contract.messages_order_error(events))
        self.assertEqual([e['type'] for e in events[:2]], ['message_start', 'ping'])
        start = [e['content_block'] for e in events if e['type'] == 'content_block_start']
        self.assertEqual([b['type'] for b in start], ['thinking', 'text', 'tool_use'])
        self.assertEqual(start[2]['name'], 'read')
        for field in ('thinking', 'text', 'partial_json'):
            data = ''.join(e['delta'].get(field, '') for e in events if e['type'] == 'content_block_delta')
            if field == 'partial_json':
                self.assertEqual(json.loads(data), {'path': value})
            else:
                self.assertEqual(data, 'check' if field == 'thinking' else 'reading')
        self.assertEqual(events[-2]['usage'], result['usage'])
        self.assertEqual(events[-2]['delta']['stop_reason'], 'tool_use')

    def test_scalar_precision_and_nested_tool(self):
        n = 9007199254740993
        schema = {'type': 'object', 'properties': {'n': {'type': 'integer'}, 'a': {'type': 'array'}}}
        self.fixture.queue(wrap(call('record', ('n', str(n)), ('a', '[true, null, {"ok": false}]'))))
        code, result = self.request(tools=[dict(name='record', input_schema=schema)])
        self.assertEqual(code, 200)
        self.assertEqual(result['content'][0]['input'], dict(n=n, a=[True, None, dict(ok=False)]))

    def test_stop_and_length(self):
        for stream in (False, True):
            for text, status, reason, stop in [('startXYignored', 'stop', 'stop_sequence', 'XY'),
                                              ('partial', 'length', 'max_tokens', None)]:
                self.fixture.queue(text, status)
                code, result = self.request(tool_choice={'type': 'none'}, stream=stream,
                                            stop_sequences=['QUIT', 'XY'])
                self.assertEqual(code, 200)
                row = result[-2]['delta'] if stream else result
                self.assertEqual((row['stop_reason'], row['stop_sequence']), (reason, stop))
                self.assertNotIn('ignored', str(result))

    def test_invalid_outputs(self):
        for stream in (True, False):
            for text, status in [(wrap(read('secret'), call()), 'stop'), (wrap(read()), 'length'),
                                 (wrap(read(), read()), 'stop'), (wrap(read()), 'cancelled'),
                                 ('plain', 'stop')]:
                self.fixture.queue(text, status)
                code, data = self.request(stream=stream, tool_choice=dict(type='any', disable_parallel_tool_use=True))
                self.assertEqual(code, 200 if stream else 502)
                err = data[-1] if stream else data
                self.assertEqual(err['type'], 'error')
                self.assertEqual(err['error']['type'], 'api_error')
                self.assertNotIn('secret', str(data))
                self.assertNotIn('message_stop', str(data))
                self.assertNotIn('tool_use', str(data))

    def test_bounded_retry(self):
        self.fixture.queue('secret' + wrap(call()))
        self.fixture.queue(wrap(read('accepted')))
        code, events = self.request(stream=True, tool_retries=1)
        self.assertEqual(code, 200)
        self.assertIsNone(contract.messages_order_error(events))
        self.assertNotIn('secret', str(events))
        self.assertIn('accepted', str(events))
        self.assertGreater(events[-2]['usage']['output_tokens'], len(host.tok.encode(wrap(read('accepted')))))

    def test_cancel_no_early_call(self):
        f = self.fixture
        seq = f.queue(wrap(read('cancelled')), 'wait')
        conn = http.client.HTTPConnection('127.0.0.1', f.port, timeout=5)
        try:
            conn.request('POST', '/v1/messages', json.dumps(dict(BASE, stream=True)))
            with conn.getresponse() as r:
                self.assertEqual(r.readline(), b'event: message_start\n')
                f.wait_for(lambda: (f.root / f'gen-{seq}').exists())
        finally:
            conn.close()
        f.wait_for(lambda: (f.root / f'stop-{seq}').exists())
        self.assertEqual((f.root / f'stop-{seq}').read_text().split()[1],
                         (f.root / f'gen-{seq}').read_text().split()[0])
        f.queue(wrap(read('fresh')))
        code, result = self.request()
        self.assertEqual(code, 200)
        self.assertEqual(result['content'][0]['input'], {'path': 'fresh'})

    def test_reject_unsupported_or_malformed_requests(self):
        use = dict(type='tool_use', id='ok', name='read', input={'path': 'x'})
        result = dict(type='tool_result', tool_use_id='ok', content='ok')
        bad = [dict(model='wrong'), dict(stream=1), dict(max_tokens=0), dict(max_tokens=True),
               dict(max_tokens=999999), dict(temperature=.5), dict(top_p=.5), dict(top_k=2),
               dict(tool_choice='required'), dict(tool_choice=dict(type='tool', name='unknown')),
               dict(tool_choice=dict(type='any', disable_parallel_tool_use=1)),
               dict(tool_choice=dict(type='none', name='read')), dict(tools=[TOOL, TOOL]),
               dict(tools=[dict(TOOL, type='computer')]), dict(tools=[dict(TOOL, defer_loading=True)]),
               dict(tools=[dict(TOOL, input_schema=[])]), dict(tools=[dict(name='read')]),
               dict(stop_sequences=['']), dict(stop_sequences='abc'), dict(stop_sequences=['x']*17),
               dict(thinking=dict(type='enabled', budget_tokens=5)), dict(reasoning_effort='high'),
               dict(system=[dict(type='image')]), dict(messages=[]), dict(messages=[dict(role='tool', content='')]),
               dict(messages=[dict(role='user', content=[dict(type='image')])]),
               dict(messages=[dict(role='assistant', content=[use, use])]),
               dict(messages=[dict(role='assistant', content=[dict(use, input='{}')])]),
               dict(messages=[dict(role='assistant', content=[use])]),
               dict(messages=[dict(role='user', content=[result])])]
        for group in ([dict(result, tool_use_id='wrong')], [result, result],
                      [dict(type='text', text='before'), result], [dict(result, is_error='yes')]):
            bad.append(dict(messages=[dict(role='assistant', content=[use]), dict(role='user', content=group)]))
        for options in bad:
            with self.subTest(options=options):
                status, err = self.request(**options)
                self.assertEqual(status, 400)
                self.assertEqual(err['type'], 'error')
                self.assertEqual(err['error']['type'], 'invalid_request_error')
        for payload in (b'{"model":"hy41","model":"hy41"}', b'{', b'{"a":1e999}'):
            code, _, data = contract.http(self.base, 'POST', '/v1/messages', raw=payload, timeout=5)
            self.assertEqual(code, 400)
            self.assertEqual(json.loads(data)['type'], 'error')


if __name__ == '__main__':
    unittest.main()
