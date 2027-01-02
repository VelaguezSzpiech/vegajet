#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Pilot-only tests of task accounting. Fake HTTP exchanges, real SQL and tool grading."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

from collect import Collector, gather, parity, prior, remaining
from common import (BUCKET, PILOT, RAW5, canonical, digest, fingerprint, identities, live,
                    localhost, paired, require, selections, sha, write)
from fixture_native import raw_counters
from regrade import Replay

BUILD = BUCKET / 'raw5/build/engines/hy41'


def scripted_block(name, args):
    pieces = ['<tool_calls:opensource><tool_call:opensource>', name]
    for key, value in args.items():
        text = value if isinstance(value, str) else canonical(value).decode()
        pieces.append(f'<arg_key:opensource>{key}</arg_key:opensource><arg_value:opensource>{text}</arg_value:opensource>')
    return ''.join(pieces) + '</tool_call:opensource></tool_calls:opensource>'


def thermal():
    return [43, 46, 90, 0, time.monotonic_ns()]


class ScriptedHTTP:
    def __init__(self, c, mode='reference'):
        self.c, self.mode = c, mode
        self.serial = 0

    def prepare(self, case, slot):
        self.case, self.slot, self.step = case, slot, 0
        self.rendered = []

    def trace(self, prompt, output, budget):
        self.serial += 1
        name = f'synthetic-{self.serial}'
        text = fingerprint(tuple(prompt))[1]
        ids = [*output, self.renderer.tok.special['<｜hy_end:opensource｜>']]
        with self.c.log.open('a') as log:
            print(f'HY41V2 BEGIN case={name} input={text} prompt={len(prompt)} context=262144 budget={budget} '
                  f'kv=8 drafts=1 reused=0 source=miss cache=off reset={int(self.c.a.reset)} detail=0', file=log)
            if self.mode=='prefill-timeout':
                print(f'HY41V2 PREFILL_CANCEL case={name} phase=groups at=0',file=log)
                print(f'HY41V2 END case={name} count=0 reason=cancelled offered=0 taken=0',file=log)
                return
            for i, t in enumerate(ids):
                ranks = ['3f800000:' + str(t) if lo <= t < hi else '00000000:' + str(lo)
                         for lo,hi in ((0,40320),(40320,80576),(80576,120832))]
                tail = (f'case={name} at={len(prompt)+i} id={t} '
                        f'r0={ranks[0]} r1={ranks[1]} r2={ranks[2]}')
                if i == 0 and len(prompt) >= 512:
                    print('HY41V2 READER', tail, file=log)
                print('HY41V2 ROW', tail, file=log)
            print(f'HY41V2 END case={name} count={len(ids)} reason=stop offered=0 taken=0', file=log)
            raw_counters(log, (BUILD/'arm.txt').read_text().strip(), name, len(ids))

    def __call__(self, port, path, deadline, body=None):
        require(port == self.c.port and deadline > time.monotonic(), 'bad scripted request')
        if path == '/health':
            return dict(model=localhost.MODEL, status='ok', context=self.c.a.ctx, active_slots=2 if self.mode=='busy' else 1,
                        parked_slots=0, waiting=0, weights='uncensored' if self.c.a.overlay else 'stock',
                        temperature=thermal())
        case, step = self.case, self.step
        tok = self.renderer.tok
        self.step += 1
        chat = path == '/v1/chat/completions'
        if chat:
            text = self.renderer.chat.render(body['messages'], body['tools'], body['reasoning_effort'],
                                             preserved_thinking=body['reasoning_history']=='preserve')
            prompt = tok.encode(text)
            self.rendered.append(text)
        else:
            require(path == '/v1/completions', 'unexpected route')
            prompt = body['prompt']
        thinking = paired.settings(case, self.slot['arm'])['reasoning_effort'] == 'high'
        hidden = f'PRIVATE-FIXTURE-{step}' if thinking else ''
        start = hidden + '</think:opensource>' if thinking else ''
        calls = step < len(case.steps)
        if calls:
            name, args, _ = case.steps[step]
            rendered = scripted_block(name, args)
            content = None
        else:
            content = canonical(case.failure if self.mode == 'wrong' else case.reference).decode()
            rendered = content
        if self.mode=='malformed':
            rendered = '<tool_calls:opensource><tool_call:opensource>invalid'
        output = tok.encode(start+rendered)
        self.trace(prompt, output, body['max_tokens'])
        if self.mode in ('malformed','false-rejection'):
            raise ValueError('invalid tool output')
        if self.mode in ('timeout','prefill-timeout'):
            raise TimeoutError
        if self.mode == 'mutated':
            output[0] = 15
        choice = dict(index=0, finish_reason='tool_calls' if calls else 'stop')
        # This authored in-memory adapter has no engine admission queue.
        info = dict(queue_ms=0.,prefix_source='miss', reused_tokens=0, drafts_offered=0, drafts_taken=0, rounds=len(output),
                    prompt_ms=0,decode_ms=0.,unknown_private_field='PRIVATE-FIXTURE-UNTRUSTED')
        if chat:
            info.update(prefill_ms=0,prompt_tok_per_s=0,decode_tok_per_s=0)
            info.update(reasoning_history=body['reasoning_history'], rendered_prompt_bytes=len(text.encode()))
            msg = dict(role='assistant', content=content)
            if hidden:
                msg['reasoning_content'] = hidden
            if calls:
                msg['tool_calls'] = [dict(id='call_' + format(self.serial,'024x'), type='function',
                    function=dict(name=name, arguments=json.dumps(args, ensure_ascii=False)))]
            choice.update(message=msg)
        else:
            # Raw endpoint begins in content mode and exposes initial untagged reasoning.
            choice.update(text=hidden+content)
        n, m = len(prompt), len(output)
        return dict(id=('chatcmpl-' if chat else 'cmpl-')+format(self.serial,'032x'),created=1,
                    model=localhost.MODEL, object='chat.completion' if chat else 'text_completion',
                    choices=[choice], usage=dict(prompt_tokens=n, completion_tokens=m, total_tokens=n+m,
                    prompt_tokens_details={'cached_tokens': 0}), timings=info, token_ids=output)


def options(out, experiment=PILOT, count=1, **kw):
    d = dict(out=out, experiment=experiment, arm='stock', blocks=3, task_id=None, count=count,
             start=0, pin=RAW5, overlay=False, reset=True, ctx=262144, trace=1, resume=[],
             split='pilot', pilot_runs=[], route='direct', cold=False)
    return SimpleNamespace(**{**d, **kw})


def rejected(fn):
    try:
        fn()
    except (ValueError, RuntimeError):
        return
    raise AssertionError('deliberate evidence error accepted')


def execute(a, mode='reference'):
    a.out.mkdir(mode=0o700)
    identity = identities(BUILD, BUCKET/'assets.json', a)
    slots, done, inputs = gather(a, identity, True)
    selected = remaining(a, slots, done)
    cmd = ['python3','-IB','/fixture/vegajet-run','serve','hy41','--ctx','262144','--port','9999',
           '--trace-committed','1','--reset-far-padding']
    if not a.overlay:
        cmd.append('--stock')
    report = dict(stage='protocol', launch=dict(command=cmd,host=identity['identities']['build']),
                  pack=RAW5, stock=not a.overlay, attempts=[], pairs=[], scope='SYNTHETIC CPU ONLY')
    c = SimpleNamespace(a=a, report=report, port=9999, log=a.out/'server.log',
        server=SimpleNamespace(poll=lambda:None), end=time.monotonic()+3600,
        cool=thermal, trace_count=0, frozen_files={}, started=time.monotonic()-.2)
    c.bind = lambda *files: live.Client.bind(c,*files)
    c.log.touch()
    driver = Collector(c, BUILD/'tokenizer.json', identity, selected, inputs, True)
    fake = ScriptedHTTP(c, mode)
    fake.renderer = paired.Renderer(BUILD/'tokenizer.json')
    import transport_guard
    def scripted(port,path,deadline,body,*,dispatch=None):
        if dispatch is not None:
            dispatch()
        response=fake(port,path,deadline,body)
        return transport_guard.decode(canonical(response),path)
    with patch.object(localhost, 'exchange', fake),patch.object(transport_guard,'exchange',scripted):
        driver.run(fake.prepare)
    log = c.log.read_text()
    if a.overlay:
        rejected(lambda:c.final_check(log))
        if identity['overlay_layout']['full_overlay']:
            log += 'OVERLAY on: 339 tensors, 3783942144 bytes\nOVERLAY exact: 3783942144 of 3783942144 bytes, COMPLETE\n'
        else:
            units = 3232665600//32
            log += f'OVERLAY on: 339 tensors, 3232665600 bytes\nOVERLAY served: {units} of {units} units of 32 bytes, COMPLETE\n'
        c.log.write_text(log)
    require(c.final_check(log) == c.trace_count == fake.serial, 'trace count')
    rejected(lambda:c.final_check(log+log))
    rejected(lambda:c.final_check(log.replace('reset=1','reset=0',1)))
    if mode=='prefill-timeout':
        marker, = [line for line in log.splitlines(True) if line.startswith('HY41V2 PREFILL_CANCEL ')]
        for old,new in ((marker,''),('count=0 reason=cancelled','count=1 reason=cancelled'),
                        ('reason=cancelled','reason=stop'),('offered=0','offered=1')):
            rejected(lambda:c.final_check(log.replace(old,new,1)))
    else:
        rejected(lambda:c.final_check(log.replace('MEASURED COPY','dropped counter',1)))
        rejected(lambda:c.final_check(log.replace('MEASURED SKIP','dropped counter',1)))
        rejected(lambda:c.final_check(log.replace('0 of 0 copied tokens right','0 of 1 copied tokens right',1)))
    # These are explicit test receipts, inadmissible in the live aggregator.
    report.update(drained=False, status='FIXTURE', native_count=c.trace_count, wall=None,
                  evidence_sha256={p.name:sha(p) for p in a.out.iterdir() if p.is_file()})
    write(a.out/'live.json', report)
    rows, _ = prior(a.out, identity, slots, offline=True, replay=Replay(BUILD/'tokenizer.json'))
    rejected(lambda:prior(a.out, identity, slots, offline=False))
    require('PRIVATE-FIXTURE-' not in (a.out/'tasks.jsonl').read_text(), 'reasoning leaked')
    return rows, identity, slots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    require(out.resolve().is_relative_to(live.ROOT.resolve()), 'bulk output required')
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    first, identity, slots = execute(options(out/'first'))
    rest, _, _ = execute(options(out/'remaining', count=60, resume=[out/'first']))
    rows = first+rest
    require([r['ordinal'] for r in rows] == list(range(60)) and all(r['solved'] for r in rows),
            'authored pilot reference or resume failed')
    require(sum(r['passed'] for r in rows) == 408 and sum(r['calls'] for r in rows)==24, 'incomplete grading')
    rejected(lambda:gather(options(out/'dup',resume=[out/'first',out/'first']),identity,True))
    rejected(lambda:remaining(options(out/'bad',task_id='confirmation-fix-12'),slots,{}))
    for mode in ('wrong','timeout','malformed','prefill-timeout'):
        task = 'pilot-tool-00' if mode=='malformed' else 'pilot-fix-00'
        result, _, _ = execute(options(out/mode, task_id=task), mode)
        require(not result[0]['solved'], 'false solve')
        if mode=='prefill-timeout':
            require(not result[0]['native_generated'] and result[0]['status']=='timeout'
                    and result[0]['observations'][0]['proposals'] is None,'unaccounted prefill cancellation')
    rejected(lambda:execute(options(out/'false-rejection',task_id='pilot-tool-00'), 'false-rejection'))
    rejected(lambda:execute(options(out/'wrong-id'), 'mutated'))
    rejected(lambda:execute(options(out/'busy'), 'busy'))
    for comparison in ('T01-direct','T01-route','T02','T04'):
        group, _, _ = execute(options(out/comparison, comparison, 3, task_id='pilot-tool-00'))
        require(len(group) == 3 and all(r['solved'] for r in group), 'paired pilot failure')
        require(all(p['commits_match'] for p in parity(group)), 'repeated control drift')
        if comparison == 'T02':
            require(group[0]['observations'][1]['history_sha256'] !=
                    group[1]['observations'][1]['history_sha256'], 'history arms collapsed')
    for enabled in (False, True):
        group, _, _ = execute(options(out/f'Q08-{enabled}', 'Q08', overlay=enabled))
        require(group[0]['settings']['overlay'] is enabled, 'wrong Q08 arm')
    group, _, _ = execute(options(out/'cold','T01-direct',cold=True))
    require(len(group)==1 and group[0]['cold'] and group[0]['startup_s']>=.2
            and group[0]['wall_s']>group[0]['request_s'], 'missing cold charges')
    for comparison in paired.PAIRS:
        cold = list(selections(comparison,3,'stock',cold=True))
        require(len(cold)==120 and all(x['cold'] for _,_,x in cold), 'invalid cold schedule')
        for count in (3,5):
            plan = list(selections(comparison, count, 'stock'))
            require(len(plan) == 180*count and all(
                plan[i][2]['arm'] == plan[i+2][2]['arm'] != plan[i+1][2]['arm']
                for i in range(0,len(plan),3)), 'bad frozen brackets')
    summary = dict(scope='OFFLINE AUTHORED PILOT CONTROLS ONLY', reference_tasks=len(rows),
                   grader_checks=sum(r['passed'] for r in rows), tool_calls=sum(r['calls'] for r in rows),
                   confirmation_inference=0, model_measurements=0, status='PASS')
    write(out/'fixture.json',summary)
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
