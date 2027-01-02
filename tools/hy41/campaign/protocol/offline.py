#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the sealed-client protocol offline. All hardware and token outputs here are synthetic."""
import argparse
import ast
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import uuid

from run import Campaign, distribution, live, metrics
from workload import HY, ROOT, Renderer, burst, fingerprint, make
from evidence import associate, parity, traces_since
from fixture_native import raw_counters
from compare import require
from canary import write

PROFILES = ROOT / 'engines/vegajet_profiles.json'


def frame():
    return [43, 46, 90, 0, time.monotonic_ns()]


def block(expected):
    parts = ['<tool_calls:opensource>']
    for name, args in expected:
        parts.append('<tool_call:opensource>' + name)
        for key, value in args.items():
            value = value if isinstance(value, str) else json.dumps(value)
            parts.append(f'<arg_key:opensource>{key}</arg_key:opensource>'
                         f'<arg_value:opensource>{value}</arg_value:opensource>')
        parts.append('</tool_call:opensource>')
    return ''.join(parts) + '</tool_calls:opensource>'


class Script:
    """CPU token replay in the handler, including deliberate invalid-generation and retry paths."""
    def __init__(self, client, renderer):
        self.client, self.renderer = client, renderer
        self.lock = threading.Lock()
        self.gone = threading.Event()
        self.scripts = {}
        self.context, self.waiting, self.last = client.a.ctx, 0, {}
        self.count = 0

    def prepare(self, p):
        text = 'REFUSED' if p.label=='bad-path' else 'safe'
        if p.expected:
            text = block(p.expected)
        if p.label == 'cancel':
            text = 'first'
        if p.label == 'required':
            # First attempt is semantically invalid. Never execute it.
            self.scripts[self.renderer.plan(p, True)['input']] = text
            text = block([('read', {'path': '../forbidden'})])
        self.scripts[self.renderer.plan(p)['input']] = text

    def ask(self, ids, new, drafts, policy, check_client, info):
        start = time.monotonic()
        self.waiting += 1
        with self.lock:
            self.waiting -= 1
            check_client()
            info['queue_ms'] = (time.monotonic() - start)*1000
            require(policy == ' off' and not drafts, 'non-isolated fixture request')
            tag = fingerprint(tuple(ids))[1]
            text = self.scripts[tag]
            tokens = self.renderer.tok.encode(text)
            cancel = text == 'first'
            if not cancel:
                tokens.append(min(self.renderer.stops))
            require(len(tokens) <= new, 'fixture output too long')
            self.count += 1
            name = 'synthetic-' + str(self.count)
            a = self.client.a
            with self.client.log.open('a') as log:
                print(f'HY41V2 BEGIN case={name} input={tag} prompt={len(ids)} context={a.ctx} budget={new} '
                      f'kv={8 if a.ctx == 262144 else 5} drafts=0 reused=0 source=miss cache=off '
                      f'reset={int(a.reset)} detail=0', file=log)
                yield ['START', name, 0, 1, 'miss']
                time.sleep(.003)
                for j, token in enumerate(tokens):
                    scores = ['3f800000:' + str(token) if lower <= token < upper else '00000000:' + str(lower)
                              for lower, upper in ((0, 40320), (40320, 80576), (80576, 120832))]
                    fields = (f'case={name} id={token} at={len(ids)+j} '
                              f'r0={scores[0]} r1={scores[1]} r2={scores[2]}')
                    if j==0 and len(ids)>=512:
                        print('HY41V2 READER',fields,file=log)
                    print('HY41V2 ROW',fields,file=log)
                reason = 'cancelled' if cancel else 'stop'
                try:
                    yield ['TOK', name, *tokens]
                    if cancel:
                        stop = time.monotonic() + 3
                        while time.monotonic() < stop:
                            time.sleep(.01)
                            check_client()
                        raise RuntimeError('fixture never received disconnect')
                finally:
                    print(f'HY41V2 END case={name} count={len(tokens)} reason={reason} offered=0 taken=0',
                          file=log, flush=True)
                    raw_counters(log, a.fixture_arm, name, len(tokens))
                yield ['END', name, reason, len(tokens)-1, 0, 0, 1]


class Offline(Campaign):
    def execute(self, label, route, probes, *args, **kw):
        for p in probes:
            self.client.engine.prepare(p)
        if kw.get('cancel'):
            self.client.engine.prepare(make('after-disconnect', 0, self.a.budget, 'Explain Python integer arithmetic.'))
        return super().execute(label, route, probes, *args, **kw)


def handler(script, renderer, source=None):
    # Load only HTTP definitions, never startup, signals, the native engine, or the real launcher.
    src = source or HY / 'hy41_serve.py'
    tree = ast.parse(src.read_bytes())
    tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and
                 node.name in ('Bad', 'history_options', 'Handler')]
    options = SimpleNamespace(prefix_ram=False, no_drafts=False, stock=True, port=0)
    env = dict(globals(), C=renderer.chat, T=renderer.tok, E=script, a=options,
               NAME='hy4.1-flash', STOPS=renderer.stops, UP=time.time(), heat=frame,
               TEMPLATE_KEY='X-VJ-Template-Key', TEMPLATES=renderer.text.TemplateTokenCache(renderer.tok))
    for name in ('Parser', 'ToolPolicy', 'ToolError', 'strict_json'):
        env[name] = getattr(renderer.text, name)
    exec(compile(tree, str(src), 'exec'), env)
    return env['Handler']


def receipt(c):
    cards = [dict(uid=hex(16**15+i)[2:], mem_mC=43000, junction_mC=46000, watts=200,
                  errors={block: dict(ue=0, de=0, ce=0) for block in ('gfx','umc','mmhub','sdma')})
             for i in range(3)]
    data = dict(scope='OFFLINE FIXTURE', health=c.request('/health'),
                launch=dict(host='f'*64, job='f'*32, initial=dict(cards=cards),
                    command=['python3','-IB','/fixture/vegajet-run','serve','hy41','--model','/fixture',
                             '--port',str(c.port),'--ctx',str(c.a.ctx),'--stock']))
    write(c.a.out / 'ready.json', data)
    return data


@contextmanager
def fixture(a, renderer, source=None):
    c = live.Client(a)
    c.log.touch()
    c.server = SimpleNamespace(poll=lambda: None)
    c.engine = Script(c, renderer)
    class FixtureServer(ThreadingHTTPServer):
        request_queue_size = 64
    with FixtureServer(('127.0.0.1', c.port), handler(c.engine, renderer,source)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield c, receipt(c)
        finally:
            server.shutdown()
            thread.join(timeout=3)


def reject(call):
    try:
        call()
    except (ValueError, RuntimeError):
        return
    raise AssertionError('deliberate mismatch was accepted')


def negatives(c, renderer, proof):
    sys.path.insert(0, str(HY.parent))
    import vegajet_router as router
    a = c.a
    bad = a.out / 'invalid-ready.json'
    opts = SimpleNamespace(attach_hy41_ready=bad, attach_hy41_context=a.ctx, attach_hy41_weights='stock',
                           cooldown_cmd=None, idle_timeout=0, backend_port=c.port)
    for k in ('wrong_port', 'wrong_ctx', 'wrong_host', 'wrong_card', 'wrong_weight', 'bad_ras'):
        data = deepcopy(proof)
        launch = data['launch']
        if k == 'wrong_port': launch['command'][8] = '6666'
        if k == 'wrong_ctx': launch['command'][10] = '5555'
        if k == 'wrong_host': launch['host'] = ''
        if k == 'wrong_card': launch['initial']['cards'].pop()
        if k == 'bad_ras': launch['initial']['cards'][0]['errors']['umc']['de'] = 1
        if k == 'wrong_weight': launch['command'].remove('--stock')
        bad.write_text(json.dumps(data))
        reject(lambda: router.Attachment(opts))
    opts.attach_hy41_ready = a.out / 'ready.json'
    attach = router.Attachment(opts)
    h = c.request('/health')
    attach.inspect(h)
    for change in (dict(model='wrong'), dict(weights='uncensored'), dict(active_slots=True),
                   dict(parked_slots=1), dict(up_seconds=44), dict(temperature=[46, 54, 126, 0, time.monotonic_ns()]),
                   dict(temperature=[46, 54, 110, 0, 1]), dict(temperature=[46, 54, 122, 1, time.monotonic_ns()])):
        reject(lambda: attach.inspect({**h, **change}))
    first = Offline(c, renderer, PROFILES, True)
    first.ports = dict(direct=c.port)
    probes = burst(1, 0, a.budget)
    report, _ = first.execute('adversarial', 'direct', probes)
    row, = report['rows']
    traces = traces_since(c.log, 0)
    for change in ('ids', 'usage', 'queue', 'cache', 'text', 'context', 'draft', 'input'):
        copy = deepcopy(row)
        altered = deepcopy(traces)
        b = next(iter(altered.values()))['begin']
        if change == 'ids': copy['ids'][0] += 1
        if change == 'usage': copy['usage']['input'] += 1
        if change == 'queue': copy['timings']['rounds'] += 1
        if change == 'cache': copy['timings']['reused_tokens'] = 2
        if change == 'text': copy['output_sha256'] = 'bad'
        if change == 'context': b['context'] = 4096
        if change == 'draft': b['drafts'] = 1
        if change == 'input': b['input'] = 'bad'
        reject(lambda: list(associate([copy], probes, altered, renderer, a)))
    tr = next(iter(traces.values()))
    altered = deepcopy(tr)
    altered['rows'][0]['r0'] = ('40000000', 1)
    require(not parity(row, row, tr, altered)['exact'], 'rank mismatch accepted')
    return 23


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--ctx', type=int, choices=[262144,524288,1048576], default=262144)
    p.add_argument('--blocks', type=int, default=1)
    args = p.parse_args()
    require(args.out.resolve().is_relative_to(live.ROOT.resolve()), 'use bulk build storage')
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    folder = args.out / 'fixture'
    folder.mkdir()
    (folder / 'tokenizer.json').symlink_to(args.tokenizer.resolve())
    for name in ('hy41_messages.py', 'hy41_text.py', 'chat_template.jinja'):
        shutil.copyfile(HY / name, folder / name)
    subprocess.run(['g++', '-std=c++20', '-O2', '-fPIC', '-shared', '-Wl,-z,defs',
                    '-I'+str(ROOT / 'include'), str(HY / 'chat_normalize.cpp'),
                    str(ROOT / 'core/spine/chat_format.cpp'), '-o', str(folder / 'chat_normalize.so')],
                   check=True, timeout=60)
    renderer = Renderer(folder)
    values = dict(ctx=args.ctx, trace=1, overlay=False, reset=True, seconds=600, stage='fixture',
                  pin='OFFLINE', route='both', widths=[1, 2, 4, 8], blocks=args.blocks, budget=24,
                  tool_budget=192, seed=1229, phase='all', offset=0,
                  fixture_arm='synthetic@k4@spec8hsjkw@copy@fixture')
    with (args.out / 'fixture.log').open('x') as out, redirect_stdout(out):
        for phase in ('negative', 'all'):
            a = SimpleNamespace(out=args.out / phase, **values)
            a.out.mkdir()
            with fixture(a, renderer) as (c, data):
                if phase == 'negative':
                    count = negatives(c, renderer, data)
                    continue
                campaign = Offline(c, renderer, PROFILES, True)
                campaign.run()
                log = c.log.read_text()
                require(c.final_check(log) == c.engine.count, 'final check did not cover all generations')
                reject(lambda: c.final_check(log + log))
                reject(lambda: c.final_check(log.replace('reset=1', 'reset=0', 1)))
                reject(lambda: c.final_check(log[:log.rfind('HY41V2 END')]))
                reject(lambda: c.final_check(log.replace('ROWS entry','dropped rows',1)))
                reject(lambda: c.final_check(log.replace('MEASURED SPEC','dropped spec',1)))
                reject(lambda: c.final_check(log.replace('MEASURED SKIP','removed bin',1)))
                reject(lambda: c.final_check(log.replace('MEASURED COPY','removed bin',1)))
                reject(lambda: c.final_check(log.replace('computed: 0 0 0','computed: 1 0 0',1)))
                for name in ['batch-0000-wire.json','batch-0000.json','dispatch-0000.json','router-plan.json',
                             'router-final.json','router-exit.json','router.log','admission-direct.json',
                             'admission-router.json','protocol-plan.json','native-commitments.json','protocol.json']:
                    saved = c.frozen_files[name]
                    c.frozen_files[name] = '0'*64
                    reject(lambda: c.final_check(log))
                    c.frozen_files[name] = saved
                    count += 1
                for key in ('attempts','pairs','protocol'):
                    saved = c.report[key]
                    c.report[key] = {}
                    reject(lambda: c.final_check(log))
                    c.report[key] = saved
                    count += 1
                require(c.final_check(log) == c.engine.count, 'final check failed after restoring fixtures')
                count += 8
                complete = traces_since(c.log,0,allow_cancel=True,arm=campaign.arm)
                for i,row in enumerate(campaign.rows):
                    if not row.get('cancelled'):
                        continue
                    probes = [make('cancel',0,512,'Write a very long numbered list of Python idioms with explanations.'),
                              make('after-disconnect',0,a.budget,'Explain Python integer arithmetic.')]
                    serial = deepcopy(campaign.rows[i:i+2])
                    names = [entry['native'][0]['case'] for entry in serial]
                    pair = {name:complete[name] for name in names}
                    require(len(list(associate(serial,probes,pair,renderer,a)))==2,'failed cancellation replay')
                    swapped = dict(reversed(list(pair.items())))
                    reject(lambda:list(associate(serial,probes,swapped,renderer,a)))
                    serial[0]['first_delta_sha256']='0'*64
                    reject(lambda:list(associate(serial,probes,pair,renderer,a)))
                    count += 2
                summary = c.report['protocol']
                require(list(metrics(campaign.rows)) and 'p95' not in distribution(range(99)) and
                        distribution(range(100))['p95'] == 94, 'percentile gate')
                require(summary['exact'] and summary['canceled'] == 2 and summary['invalid_outputs'] == 8
                        and summary['tool_requests'] == 88 and summary['tool_expected_matches'] == 80
                        and summary['streamed_tool_requests']==44,
                        'fixture comparison or negative controls failed')
                require(all(g['control_over_candidate'] is None for g in summary['blocks']),
                        'synthetic performance must not be reported')
                write(a.out / 'fixture-pairs.json', c.report['pairs'])
    print(json.dumps(dict(scope='OFFLINE SYNTHETIC CPU ONLY', faults_rejected=count,
                          requests=summary['requests'], canceled=summary['canceled'],
                          parity_checks=summary['parity_checks'], status='PASS')))


if __name__ == '__main__':
    main()
