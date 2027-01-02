# SPDX-License-Identifier: AGPL-3.0-only
"""CPU only. Exercise staged HTTP code with a scripted token source on an ephemeral port."""
import ast
from collections import deque
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import select
import sys
import threading
import time
from types import SimpleNamespace
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import paired
from hy41_text import Chat, Parser, ToolPolicy, ToolError, strict_json
from transport.localhost import Client, MODEL


class EngineFixture:
    context = 262144
    waiting = 0
    gone = threading.Event()
    last = {}

    def __init__(self):
        self.outputs = deque()
        self.requests = []

    def ask(self, ids, new, drafts, policy, check_client, info):
        self.requests.append((ids, new, drafts, policy))
        answer, end = self.outputs.popleft()
        yield ['START', 'fixture', '0', '1', 'miss']
        yield ['TOK', 'fixture', *answer]
        yield ['END', 'fixture', end, '1', '0', '0', '1']


def fixture(tok, engine):
    # Import only the three staged HTTP definitions, never module startup or Engine.
    source = ROOT.parent/'hy41_serve.py'
    tree = ast.parse(source.read_bytes())
    tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                 and node.name in ('Bad', 'history_options', 'Handler')]
    options = SimpleNamespace(stock=True, no_drafts=False, prefix_ram=False)
    env = dict(globals(), E=engine, T=tok, C=Chat(tokenizer=tok), NAME=MODEL, UP=time.time(),
               a=options, heat=lambda: None, TEMPLATE_KEY='X-VJ-Template-Key',
               STOPS=[tok.special[f'<｜hy_{k}:opensource｜>'] for k in ('start', 'end')])
    exec(compile(tree, str(source), 'exec'), env)

    class Capture(env['Handler']):
        def reply(self, status, body, *args, **kwargs):
            if status == 200 and self.command == 'POST':
                self.server.mutate(body)
            return super().reply(status, body, *args, **kwargs)

    return ThreadingHTTPServer(('127.0.0.1', 0), Capture)


def cluster(name, args):
    fields = ''.join(f'<arg_key:opensource>{key}</arg_key:opensource>'
                     f'<arg_value:opensource>{v if isinstance(v,str) else json.dumps(v)}</arg_value:opensource>'
                     for key, v in args.items())
    return (f'<tool_calls:opensource><tool_call:opensource>{name}{fields}'
            '</tool_call:opensource></tool_calls:opensource>')


class Transport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = os.environ['HY_TOKENIZER']
        cls.renderer = paired.Renderer(path)
        cls.tok = cls.renderer.tok
        cls.engine = EngineFixture()
        cls.server = fixture(cls.tok, cls.engine)
        cls.addClassCleanup(cls.server.server_close)
        cls.identity = dict(tokenizer=cls.renderer.identity[0], template=cls.renderer.identity[1],
                            overlay=None, **{k:'a'*64 for k in ('build','pack','engram','draft','runtime','settings')})
        cls.client = Client(path, (cls.server.server_port, cls.identity))
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.server.shutdown)
        cls.cases = list(paired.suite('pilot'))
        cls.tool = next(c for c in cls.cases if c.kind == 'tool')
        cls.reason = next(c for c in cls.cases if c.kind == 'reason')

    def setUp(self):
        self.engine.outputs.clear()
        self.engine.requests.clear()
        self.server.mutate = lambda body: None

    def enqueue(self, text, end='stop'):
        self.engine.outputs.append((self.tok.encode(text), end))

    def trial(self, case, arm):
        with redirect_stdout(io.StringIO()):
            return paired.trial(case, dict(arm=arm, cold=False, id=case.id), self.client, self.renderer, None)

    def test_schedule(self):
        for comparison, pair in paired.PAIRS.items():
            warm = list(paired.schedule('pilot', comparison, False))
            self.assertEqual(len(warm), 540)
            for i in range(0, len(warm), 3):
                triple = [s for c,s in warm[i:i+3]]
                self.assertEqual(len({(s['id'],s['block']) for s in triple}), 1)
                self.assertEqual([s['leg'] for s in triple], [0,1,2])
                self.assertEqual({s['arm'] for s in triple}, set(pair))
                self.assertEqual(triple[0]['arm'], triple[2]['arm'])
            for block in range(3):
                self.assertEqual({s['id'] for _,s in warm[block*180:(block+1)*180]}, {c.id for c in self.cases})
            cold = list(paired.schedule('pilot', comparison, True))
            self.assertEqual(len(cold), 120)
            for (_,a),(_,b) in zip(cold[::2], cold[1::2]):
                self.assertEqual(a['id'], b['id'])
                self.assertEqual({a['arm'], b['arm']}, set(pair))

    def test_exact_raw_ids_and_reasoning(self):
        for arm in ('high','no_think','route','full','cache'):
            prefix = '' if arm == 'no_think' else 'hidden</think:opensource>'
            self.enqueue(prefix+json.dumps(self.reason.reference))
            row = self.trial(self.reason, arm)
            self.assertEqual(row['status'], 'solved')
            self.assertEqual(row['reason_tokens'], len(self.tok.encode('hidden')) if prefix else 0)
            ids, budget, drafts, policy = self.engine.requests[-1]
            self.assertEqual((budget,drafts,policy), (4096,True,' off'))
            self.assertEqual(paired.digest(paired.canonical(ids)), row['turns'][0]['ids_sha256'])
            self.assertNotIn('hidden', json.dumps(row))

    def test_workflows(self):
        for case in (c for c in self.cases if c.kind == 'tool'):
            for arm in ('strip','preserve','route'):
                prefix = '' if arm == 'route' else 'hidden</think:opensource>'
                for name,args,_ in case.steps:
                    self.enqueue(prefix+cluster(name,args))
                self.enqueue(prefix+json.dumps(case.reference))
                row = self.trial(case,arm)
                self.assertEqual((row['status'], row['calls']), ('solved',2), (case.id,arm,row))
                self.assertNotIn('hidden',json.dumps(row))
                budget = 4096
                for i, (ids,limit,drafts,policy) in enumerate(self.engine.requests[-3:]):
                    self.assertEqual((limit,drafts,policy), (budget,True,' off'))
                    self.assertEqual(paired.digest(paired.canonical(ids)), row['turns'][i]['ids_sha256'])
                    rendered = b''.join(self.tok.raw(t) for t in ids)
                    self.assertEqual(rendered.count(b'hidden'), i if arm=='preserve' else 0)
                    if i < 2:
                        budget -= len(self.tok.encode(prefix+cluster(*case.steps[i][:2])))

    def test_no_dispatch_or_partial_commit(self):
        case = self.tool
        name,args,_ = case.steps[0]
        good = cluster(name,args)
        for bad in (cluster('exec',{'code':'raise SystemExit'}), cluster(name,{'key':'wrong'}),
                    good+good, good+'trailing', 'mixed'+good, json.dumps(case.reference)):
            self.enqueue('hidden</think:opensource>'+bad)
            row = self.trial(case,'preserve')
            self.assertEqual((row['status'],row['calls'],len(row['turns'])),('invalid',0,1))
        self.enqueue('</think:opensource>'+good)
        self.enqueue('</think:opensource>'+good)
        row = self.trial(case,'strip')
        self.assertEqual((row['status'],row['calls']),('invalid',1))

    def test_tampered_call_never_reaches_simulator(self):
        def tamper(body):
            call = body['choices'][0]['message']['tool_calls'][0]
            call['function']['name'] = 'exec'
        self.server.mutate = tamper
        self.enqueue('</think:opensource>'+cluster(*self.tool.steps[0][:2]))
        row = self.trial(self.tool,'strip')
        self.assertEqual((row['status'],row['calls'],len(self.engine.requests)), ('invalid',0,1))

    def test_stalled_response(self):
        released = threading.Event()
        entered = threading.Event()
        def stall(body):
            entered.set()
            released.wait(2)
        self.server.mutate = stall
        self.enqueue('1')
        req = dict(messages=[dict(role='user',content='demo')],tools=[],reasoning_effort='no_think',
                   temperature=0,prefix_cache='off',drafts=True,max_tokens=1)
        _,ids,_ = self.renderer.render(req,False)
        session = self.client.begin(cold=False,overlay=False,deadline=time.monotonic()+3)
        start = time.monotonic()
        try:
            with redirect_stdout(io.StringIO()), self.assertRaises(TimeoutError):
                session.complete(req,ids,start+0.2)
            self.assertTrue(entered.is_set())
            self.assertLess(time.monotonic()-start,1.5)
            self.assertEqual(len(self.engine.requests),1)
        finally:
            released.set()

    def test_fail_closed(self):
        for mutate in (lambda b:b['usage'].update(prompt_tokens=1),
                       lambda b:b['timings'].update(tool_retries=1),
                       lambda b:b['timings'].update(reused_tokens=1),
                       lambda b:b.update(token_ids=[False]),
                       lambda b:b['choices'][0].update(text='altered')):
            self.server.mutate = mutate
            self.enqueue('1')
            self.assertEqual(self.trial(self.reason,'no_think')['status'],'invalid')
        self.assertEqual(len(self.engine.requests),5)
        self.server.mutate = lambda b: None
        self.enqueue('1','length')
        self.assertEqual(self.trial(self.reason,'no_think')['status'],'length')

    def test_binding_and_deadline(self):
        self.assertEqual(self.client.identity(overlay=False), self.identity)
        with self.assertRaises(ValueError):
            self.client.identity(overlay=True)
        with self.assertRaises(RuntimeError):
            self.client.begin(cold=True,overlay=False,deadline=time.monotonic()+1)
        with self.assertRaises(TimeoutError):
            self.client.begin(cold=False,overlay=False,deadline=time.monotonic()-1)
        deadline = time.monotonic()+3
        session = self.client.begin(cold=False,overlay=False,deadline=deadline)
        req = dict(messages=[dict(role='user',content='demo')],tools=[],reasoning_effort='high',
                   temperature=0,prefix_cache='off',drafts=True,max_tokens=1)
        with self.assertRaises(ValueError):
            session.complete(req,[1],deadline)
        self.assertFalse(self.engine.requests)


if __name__ == '__main__':
    unittest.main()
