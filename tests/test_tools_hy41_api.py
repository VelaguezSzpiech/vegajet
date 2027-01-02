#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the supported HY4 host, real parser, pipes and swarm delegate on CPU.

Use synthetic tokenizer vocabulary and a pipe worker instead of a sealed GPU pack. The
protocol worker emits deterministic verifier batches of widths 1..4 (all occur in
vegajet-workshop: mri/hy41-flash/1227/steps.csv), not inference results or timings.
"""
import contextlib
import http.client
import json
import os
from pathlib import Path
import selectors
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
WORKER = '''#!/usr/bin/env python3
import os, sys
args = sys.argv
i, o = map(int, args[args.index('--serve') + 1].split(':'))
src, dst = os.fdopen(i), os.fdopen(o, 'w', buffering=1)
print('READY', args[args.index('--context') + 1], file=dst)
waiting = set()
for line in src:
    w = line.split()
    with open(os.environ['HY4_TEST_EVENTS'], 'a') as log:
        print(w[0], w[1], w[2] if w[0] == 'GEN' else '-', file=log)
    if w[0] != 'GEN':
        if w[0] == 'STOP' and w[1] in waiting:
            waiting.remove(w[1])
            print('END', w[1], 'cancelled', 1, 0, 0, 1, file=dst)
        continue
    req, budget, eos, tag = w[1], int(w[2]), int(w[4].split(',')[0]), int(w[6])
    print('START', req, 0, 1, 'miss', file=dst)
    width = tag if 1 <= tag <= 4 else 4
    tokens = list('AäSTOPX'.encode()) if 1 <= tag <= 4 else list(b'OK')
    ids = list(map(int, w[6:6 + int(w[5])]))
    if ids[-1:] == [258]:  # fixture <think>
        tokens = [ord('R')]
    elif ids[-2:] == [259, 10]:  # fixture </think> + newline => continuation
        tokens = list(b'OKSTOPX')
    tokens = tokens[:budget]
    if ids[-2:] == [259, 10] and b'bad-cont' in bytes(i if i < 256 else 0 for i in ids):
        tokens = [ord('Z')] * (budget + 1)
    if tag == 250:
        tokens = [65] * (budget + 1)  # malformed native overrun
    elif tag == 251:
        tokens = [65, eos, 66]  # malformed interior EOS
    elif tag == 252:
        tokens = [65, eos]  # legal terminal EOS; not billable
    elif tag == 253:
        tokens = list(b'OKSTOPX')  # native slot remains occupied until explicit STOP
    elif tag == 254:
        print('END', req, 'cancelled', 1, 0, 0, 1, file=dst)
        continue
    for at in range(0, len(tokens), width):
        print('TOK', req, *tokens[at:at + width], file=dst)
    if tag == 253:
        waiting.add(req)
        continue
    print('END', req, 'length' if tag in (1, 2, 3, 4) else 'stop', 1, 0, 0, 1, file=dst)
'''


def tokenizer_fixture():
    # Build the same byte alphabet as ByteLevel with a trivial (no merges) vocab.
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    remap = {b: chr(b) for b in direct}
    remap.update({b: chr(256 + k) for k, b in enumerate(i for i in range(256) if i not in direct)})
    names = ['<｜hy_end:opensource｜>', '<｜hy_start:opensource｜>']
    for label in ('think', 'tool_calls', 'tool_call', 'arg_key', 'arg_value'):
        names += [f'<{label}:opensource>', f'</{label}:opensource>']
    return {'model': {'vocab': {v: k for k, v in remap.items()}, 'merges': []},
            'added_tokens': [{'content': name, 'id': 256 + i} for i, name in enumerate(names)],
            'pre_tokenizer': {'pretokenizers': [{'type': 'Split', 'pattern': {'Regex': '(?s:.+)'}}] * 3 +
                                               [{'type': 'ByteLevel'}]}}


@unittest.skipUnless(sys.platform.startswith("linux"), "the HY4 worker and delegate require Linux")
class HY4Wire(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        home = Path(tmp.name)
        cls.events = home / 'events'
        bindir = home / 'bin'
        bindir.mkdir()
        (bindir / 'hy41-delegate').symlink_to(ROOT / 'tools/swarm/hy41_delegate.py')
        env = dict(os.environ, HOME=str(home), VEGAJET_HOME=str(home), VEGAJET_BIN=str(bindir),
                   HY4_TEST_EVENTS=str(cls.events), SWARM_STATE_DIR=str(home / 'state'),
                   PATH=os.pathsep.join(map(str, (bindir, Path(sys.executable).parent, os.environ['PATH']))))
        for key in ('SWARM_PROFILE', 'SWARM_USE_ROUTER', 'SWARM_EFFORT'):
            env.pop(key, None)
        # The real build requires a sealed input pack and a watched device ID.
        # Neither is available on CPU CI. Do not invent a seal or disable a guard:
        # stage only the same supported Python host assets the pack builder copies.
        stage = home / 'host'
        stage.mkdir()
        for name in ('hy41_serve.py', 'hy41_text.py', 'chat_template.jinja', 'page.html'):
            shutil.copyfile(ROOT / 'tools/hy41' / name, stage / name)
        server = stage / 'hy41_serve.py'
        (stage / 'tokenizer.json').write_text(json.dumps(tokenizer_fixture()))
        (stage / 'arm.txt').write_text('0\n')
        native = stage / 'hy41_flash'
        native.write_text(WORKER)
        native.chmod(0o700)
        proc = subprocess.Popen([sys.executable, '-Bu', str(server),
                                 '--stock', '--ctx', '4096', '--port', '0'],
                                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        def shutdown():
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate(timeout=5)
        cls.addClassCleanup(shutdown)
        with selectors.DefaultSelector() as sel:
            sel.register(proc.stdout, selectors.EVENT_READ)
            if not sel.select(12):
                raise AssertionError('staged HY4 HTTP service did not start')
            line = proc.stdout.readline()
        if 'ready on http://127.0.0.1:' not in line:
            raise AssertionError('staged HY4 service failed to start: ' + line.strip())
        cls.port = int(line.split('127.0.0.1:')[1].split(',')[0])
        cls.env = dict(env, HY41_PORT=str(cls.port))

    def request(self, payload, chat=False):
        path = '/v1/chat/completions' if chat else '/v1/completions'
        with contextlib.closing(http.client.HTTPConnection('127.0.0.1', self.port, timeout=5)) as conn:
            conn.request('POST', path, json.dumps(payload), {'Content-Type': 'application/json'})
            resp = conn.getresponse()
            raw = resp.read().decode()
            return resp.status, (raw if resp.getheader('Content-Type') == 'text/event-stream' else json.loads(raw))

    def log(self):
        return self.events.read_text().splitlines() if self.events.exists() else []

    def test_invalid_budget_and_stops_before_admission(self):
        prior = self.log()
        for bad in ({'max_completion_tokens': 0, 'max_tokens': 16}, {'max_tokens': False},
                    {'stop': [3]}, {'stop': ['ok', '']}, {'stop': {}}, {'stop': ''}):
            for streaming in (False, True):
                with self.subTest(bad=bad, stream=streaming):
                    code, body = self.request(dict(bad, prompt=[1], stream=streaming))
                    self.assertEqual(code, 400)
                    self.assertEqual(body['error']['type'], 'invalid_request_error')
        self.assertEqual(self.log(), prior, 'invalid input reached the native worker')

    def test_real_parser_verifier_widths_and_no_tail(self):
        for width in range(1, 5):
            for streaming in (False, True):
                q = dict(prompt=[width], max_tokens=8, stop=['unused', 'äST'],
                         stream=streaming, return_token_ids=True)
                with self.subTest(width=width, streaming=streaming):
                    code, body = self.request(q)
                    self.assertEqual(code, 200)
                    if streaming:
                        events = [line[6:] for line in body.splitlines() if line.startswith('data: ')]
                        self.assertEqual(events[-1], '[DONE]')
                        data = [json.loads(e) for e in events[:-1]]
                        self.assertEqual(''.join(e['choices'][0]['text'] for e in data), 'A')
                        body = data[-1]
                    else:
                        self.assertEqual(body['choices'][0]['text'], 'A')
                        self.assertEqual(body['token_ids'], list('AäST'.encode()))
                    self.assertEqual(body['choices'][0]['finish_reason'], 'stop')
                    self.assertEqual(body['usage']['completion_tokens'], 5)
        # The next request must own the slot and must not inherit the held prefix.
        _, body = self.request({'prompt': [4], 'max_tokens': 4, 'stop': 'STOP'})
        self.assertEqual(body['choices'][0]['text'], 'AäS')

    def test_cancel_is_acknowledged_before_next_native_request(self):
        before = len(self.log())
        _, limited = self.request({'prompt': [253], 'max_tokens': 8, 'stop': 'STOP'})
        self.assertEqual((limited['choices'][0]['text'], limited['usage']['completion_tokens']), ('OK', 6))
        code, normal = self.request({'prompt': [252], 'max_tokens': 1})
        self.assertEqual((code, normal['choices'][0]['text']), (200, 'A'))
        events = [row.split() for row in self.log()[before:]]
        self.assertEqual([e[0] for e in events], ['GEN', 'STOP', 'GEN'])
        self.assertEqual(events[0][1], events[1][1])
        self.assertNotEqual(events[0][1], events[2][1])

    def test_protocol_errors_fail_closed_and_slot_recovers(self):
        for tag in (250, 251, 254):
            payload = {'prompt': [tag], 'max_tokens': 3}
            code, reply = self.request(payload)
            self.assertEqual(code, 502)
            self.assertNotIn('choices', reply)
            _, wire = self.request(dict(payload, stream=True))
            data = [line[6:] for line in wire.splitlines() if line.startswith('data: ')]
            self.assertEqual(len(data), 2)
            self.assertIn('error', json.loads(data[0]))
            self.assertEqual(data[1], '[DONE]')
        code, reply = self.request({'prompt': [252], 'max_tokens': 1, 'return_token_ids': True})
        self.assertEqual((code, reply['token_ids'], reply['usage']['completion_tokens']), (200, [65], 1))

    def test_real_delegate_and_wire_precedence(self):
        proc = subprocess.run([sys.executable, str(ROOT / 'vegajet-run'), 'delegate', '--model', 'hy41',
                               '--effort', 'off', '--max-tokens', '2', '--json', 'ping'],
                              capture_output=True, text=True, timeout=12, env=self.env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        reply = json.loads(proc.stdout)['replies'][0]
        self.assertEqual((reply['text'], reply['usage']['completion_tokens']), ('OK', 2))
        self.assertEqual(reply['swarm_metrics']['generated'], 2)
        for completion, expected in ((None, 7), (3, 3)):
            code, _ = self.request({'prompt': [1], 'max_tokens': 7, 'max_completion_tokens': completion})
            self.assertEqual(code, 200)
            self.assertEqual(int([x for x in self.log() if x.startswith('GEN ')][-1].split()[2]), expected)
        # Keep the new pack's explicit rejection of requests beyond available room.
        before = self.log()
        self.assertEqual(self.request({'prompt': [1], 'max_tokens': 9000})[0], 400)
        self.assertEqual(self.log(), before)


    def test_reasoning_continuation_shares_one_hard_budget(self):
        base = {'messages': [{'role': 'user', 'content': 'ping'}], 'reasoning_effort': 'max',
                'thinking_budget': 1, 'return_token_ids': True}
        for budget, stop, expected, requested in ((1, None, 'R', [1]),
                                                  (3, None, 'ROK', [3, 2]),
                                                  (9, 'KS', 'ROKS', [9, 8])):
            with self.subTest(budget=budget):
                before = len(self.log())
                code, reply = self.request(dict(base, max_tokens=budget, stop=stop), chat=True)
                self.assertEqual(code, 200, reply)
                self.assertEqual(reply['token_ids'], list(expected.encode()))
                self.assertEqual(reply['usage']['completion_tokens'], len(expected))
                self.assertEqual(reply['choices'][0]['message']['reasoning_content'], 'R')
                self.assertEqual(reply['choices'][0]['message']['content'], 'O' if stop else expected[1:])
                budgets = [int(x.split()[2]) for x in self.log()[before:] if x.startswith('GEN ')]
                self.assertEqual(budgets, requested)
        broken = dict(base, messages=[{'role': 'user', 'content': 'bad-cont'}], max_tokens=3)
        code, reply = self.request(broken, chat=True)
        self.assertEqual(code, 502)
        self.assertNotIn('choices', reply)

if __name__ == '__main__':
    unittest.main()
