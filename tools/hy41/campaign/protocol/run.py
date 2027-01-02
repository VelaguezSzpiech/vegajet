#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Controlled B03, T03 and T04 client. The only live owner is campaign/live.py."""
import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import math
from pathlib import Path
import random
import statistics
import sys
import time

from workload import HERE, HY, ROOT, Renderer, TOOLS, burst, digest, make, template, tools
from evidence import associate, commitments, parity, parse_traces
from measure import trace_slice
from http_probe import attached, batch, receipt, refuse
from compare import require
from canary import sha
sys.path.insert(0, str(HERE.parent))
import live
import admissions
import pack_identity


def distribution(values):
    values = sorted(values)
    if not values:
        return None
    result = dict(n=len(values), median=statistics.median(values), maximum=values[-1])
    if len(values) >= 100:
        result['p95'] = values[math.ceil(.95*len(values))-1]
    return result


def metrics(rows):
    cells = {}
    for row in rows:
        if row.get('cancelled') or row.get('rejected'):
            continue
        key = row['route'], row['arm'], row['clients'], row['path']
        cells.setdefault(key, []).append(row)
    for (route, arm, n, path), group in cells.items():
        timings = {}
        for field in ('client_queue_ms', 'router_queue_ms', 'engine_queue_ms', 'engine_ttft_ms',
                      'wire_ttft_ms', 'wall_ms', 'arrival_wall_ms'):
            timings[field] = distribution(r[field] for r in group if field in r)
        for field in ('render_ms', 'tokenize_ms', 'prompt_ms', 'decode_ms'):
            timings[field] = distribution(r['timings'][field] for r in group if field in r['timings'])
        yield dict(route=route, arm=arm, clients=n, path=path, n=len(group), timings=timings,
                   committed=sum(r['commit_count'] for r in group),
                   delivered=sum(len(r['ids']) for r in group),
                   retry_tokens=sum(r['retry_tokens'] for r in group),
                   template_ids_reused=sum(r['timings'].get('template_tokens_reused', 0) for r in group))


def admission_time(frame,start,last):
    require(len(frame)==5 and all(type(v) is int for v in frame)
            and 0<frame[0]<=65 and 0<frame[1]<=74 and 0<frame[2]<=118 and frame[3]==0
            and 0<=round(start*1e9)-frame[4]<=750_000_000 and last>start,
            'stale or invalid HTTP admission')
    return dict(temperature=frame,start=start,wall=last-start)


def batch_attempt(name,report):
    rows=report['rows']
    stamp=admission_time(report['temperature'],report['start'],max(r['done'] for r in rows))
    require(all(report['start']<=r['sent']<r['done'] for r in rows),'HTTP outside batch')
    return dict(batch=name,route=rows[0]['route'],label=rows[0]['arm'],requests=len(rows),
                intervals=[[round(r['sent']*1e9),round(r['done']*1e9)] for r in rows],
                seconds=report['wall_seconds'],rejected=sum(r.get('rejected',False) for r in rows),**stamp)


class Campaign:
    def __init__(self, client, renderer, profiles, offline=False):
        self.client, self.a = client, client.a
        self.renderer, self.profiles = renderer, profiles
        self.strict = renderer.text.strict_json
        self.rng = random.Random(self.a.seed)
        self.references = {}
        self.decisions = {}
        self.commits = []
        self.client.final_check = self.final_check
        self.ids = set()
        self.stream_ids = set()
        self.blocks = []
        self.rows = []
        self.offline = offline
        self.arm = self.a.fixture_arm if offline else (live.BUILD/'arm.txt').read_text().strip()
        self.batches = []
        self.admitted = []
        self.frozen_report = None

    @contextmanager
    def dispatched(self,route,frame,start,phase):
        # Preserve evidence even when parsing, the drain fence or the
        # native evidence check fails. Never serialize headers or bodies.
        index=len(self.admitted)
        tag=f'dispatch-{index:04d}'
        item=dict(route=route,temperature=frame,start=start)
        receipt(self.client,tag+'.json',item)
        self.admitted.append(item)
        progress=dict(phase=phase,observations=[])
        try:
            yield progress
        except BaseException as error:
            end=time.monotonic()
            keys=('route','path','sent','done','status','stream','lane','cancelled',
                  'request_bytes','payload_sha256','headers_ms','wall_ms','router_queue_ms',
                  'sse_sha256','sse_bytes','sse_events','first_delta_sha256','delivered_text_deltas',
                  'delivered_text_sha256','wire_ttft_ms','delta_ms','decline_sha256','decline_code',
                  'length_fields','declared_bytes','media_fields','media_type')
            safe=[{k:row[k] for k in keys if k in row} for row in progress['observations']]
            receipt(self.client,'failed-'+tag+'.json',dict(**item,phase=progress['phase'],
                    error_type=type(error).__name__,end=end,wall=end-start,observations=safe,
                    credit=False))
            raise

    def credit(self):
        return digest({key: self.client.report[key] for key in ('attempts', 'pairs', 'protocol')})

    def final_check(self, log, *, interim=False):
        complete = parse_traces(log, allow_cancel=True,arm=self.arm)
        final = list(commitments(complete, self.renderer.stops))
        require(final and final == self.commits and len(final) == self.client.trace_count,
                'native order, trace, ranks, IDs, stop, or source changed after collection')
        c = self.client
        if self.frozen_report is not None:
            require(self.credit() == self.frozen_report, 'reported outcomes changed')
            expected = {name + end for name in self.batches for end in ('.json', '-wire.json')}
            require({p.name for p in self.a.out.glob('batch-*.json')} == expected,
                    'unexpected or missing batch receipts')
            required = expected | {'protocol-plan.json', 'native-commitments.json', 'protocol.json'}
            required.update(f'dispatch-{i:04d}.json' for i in range(len(self.admitted)))
            require(not any(self.a.out.glob('failed-dispatch-*.json')),'incomplete dispatch')
            if not self.offline:
                required.add('latency.json')
            if self.a.route != 'direct':
                required.update(('router-plan.json','router.log','router-final.json','router-exit.json'))
            if self.a.phase in ('tools','stream-tools','all'):
                required.update(f'admission-{route}.json' for route in self.ports if
                                self.a.route in ('both', route))
            require(required <= c.frozen_files.keys(), 'missing creation-time binding')
            attempts=[]
            for name in required:
                path = self.a.out / name
                require(path.is_file() and not path.is_symlink() and sha(path) == c.frozen_files[name],
                        'changed protocol receipt ' + name)
                if name.startswith('batch-') and not name.endswith('-wire.json'):
                    attempts.append(batch_attempt(path.stem,self.strict(path.read_bytes())))
                if name.startswith('admission-'):
                    attempts.extend(self.strict(path.read_bytes()))
            attempts.sort(key=lambda t:t['start'])
            for i,(before,after) in enumerate(zip(self.admitted,attempts,strict=True)):
                raw=self.strict((self.a.out/f'dispatch-{i:04d}.json').read_bytes())
                require(digest(raw)==digest(before)==digest({k:after[k] for k in before}),
                        'changed admission receipt')
            require(digest(attempts)==digest(c.report['attempts']) and
                    all(x['start']+x['wall']<=y['start'] for x,y in zip(attempts,attempts[1:])),
                    'admission frames, order or response intervals changed')
            admissions.bind(self.a.out,c.report,self.a.route,log,complete=not (interim or self.offline))
        return len(final)

    def execute(self, label, route, probes, concurrent=False, keys=None, stream=False, cancel=False):
        client, a = self.client, self.a
        port = self.ports[route]
        plans = [self.renderer.plan(p) for p in probes]
        require(len(set(p['input'] for p in plans)) == len(plans), 'ambiguous batch input')
        estimate = 4 + sum((plan['prompt'] + (self.renderer.plan(p, True)['prompt']
                                if p.payload.get('tool_retries') else 0))/110 + p.payload['max_tokens']/30
                           for plan, p in zip(plans, probes, strict=True))
        before = client.cool()
        start = time.monotonic()
        require(client.end-time.monotonic() > estimate, 'insufficient guarded lease time for batch')
        offset = client.log.stat().st_size
        with self.dispatched(route,before,start,'wire') as journal:
            rows, tickets, wall = batch(client, route, port, probes, self.strict, concurrent, keys, stream, cancel,
                                             observations=journal['observations'])
            name = f'batch-{len(self.rows):04d}'
            for row in rows:
                row.update(batch=name, arm=label, concurrent=concurrent, clients=len(plans))
            # Keep the actual HTTP observation even if validation fails. Never write bearer keys.
            receipt(client, name + '-wire.json', dict(rows=rows, plans=plans, seconds=wall,
                                                         temperature=before,start=start))
            if cancel:
                # Use a fresh request on the same connection path as a drain fence. Its
                # generation cannot start before the engine acknowledges the prior STOP.
                fresh = make('after-disconnect', 0, a.budget, 'Explain Python integer arithmetic.')
                journal['phase']='drain'
                follow, _, _ = batch(client, route, port, [fresh], self.strict, False,
                                     observations=journal['observations'])
                rows.extend(follow)
                probes = [*probes, fresh]
                follow[0].update(batch=name, arm='drain', concurrent=False, clients=1)
            journal['phase']='native'
            expected = len(rows)+sum(row.get('timings',{}).get('tool_retries',0) for row in rows)
            traces = parse_traces(trace_slice(client,offset,expected),
                                  allow_cancel=cancel or probes[0].expected is not None,arm=self.arm)
            matched = list(associate(rows, probes, traces, self.renderer, a))
            journal['phase']='post-native'
            self.commits.extend(commitments(traces, self.renderer.stops))
            client.trace_count += len(traces)
            for row, probe, tr in zip(rows, probes, matched, strict=True):
                if row.get('stream'):
                    require(row['stream_id'] not in self.stream_ids,'reused stream ID')
                    self.stream_ids.add(row['stream_id'])
                for cid in row.get('call_ids', []):
                    require(cid not in self.ids, 'duplicate tool ID across requests')
                    self.ids.add(cid)
                if row.get('cancelled'):
                    continue
                plan = row['native'][0]['input']
                # Deliberately separate policy and retry arms, even with identical prompt bytes.
                policy = (probe.label, probe.payload.get('tool_retries', 0))
                key = (plan['sha256'], probe.payload['max_tokens'], policy)
                outcome = 'invalid_tool_output' if row.get('invalid_tool_output') else row['status']
                decision = outcome, len(row['native']), row['retry_tokens'], row.get('task_ok')
                old = self.decisions.setdefault(key, decision)
                if decision != old:
                    client.report['pairs'].append(dict(exact=False, commits_match=False, diagnostic_match=False,
                            wire_match=False, control=old, candidate=decision, label=probe.label,
                            first_difference='HTTP outcome, retry count or discarded budget'))
                    continue
                if key in self.references:
                    ref, initial = self.references[key]
                    check = parity(ref, row, initial, tr)
                    check.update(control=ref['batch'], candidate=name, lane=row['lane'], label=probe.label)
                    row['parity'] = check
                    client.report['pairs'].append(check)
                else:
                    self.references[key] = (row, tr)
            self.rows.extend(rows)
            report = dict(rows=rows, temperature=before, start=start,wall_seconds=wall, requests=len(plans),
                          native_order=list(traces), native_overlap=False, active_slots=1,
                          offered_clients=len(plans) if concurrent else 1)
            if not cancel and not self.offline:
                report['http_output_tokens_per_s'] = sum(r.get('usage', {}).get('output', 0) for r in rows)/wall
                rates = [len(r['ids'])*1000/r['arrival_wall_ms'] for r in rows if 'ids' in r]
                report['delivered_ids_per_s'] = sum(len(r.get('ids', [])) for r in rows)/wall
                if len(rates) == len(rows) and sum(rates):
                    report['jain_delivered_rate'] = sum(rates)**2 / (len(rates) * sum(v*v for v in rates))
            receipt(client, name + '.json', report)
            self.batches.append(name)
            client.report['attempts'].append(batch_attempt(name,report))
            print(name, route, label, len(rows), 'serialized engine', round(wall, 3), 's', flush=True)
        return report, tickets

    def bracket(self, kind, n, block, route, order):
        a = self.a
        probes = (burst if kind == 'burst' else template)(n, block, a.budget)
        def cache(hit):
            return [replace(p.change(template_cache=True), hit=hit) for p in probes]
        tickets = None
        if kind == 'template':
            _, tickets = self.execute('prime', route, cache(False), True)
            require(len(set(tickets)) == n, 'private bearer key collision')
            if block == a.offset:
                wrong = tickets[1:] + tickets[:1] if n > 1 else ['unknown-key']
                self.execute('foreign-ticket', route, cache(False), True, wrong)
                for label, changed in [('tool-order', TOOLS[::-1]),
                                       ('tool-schema', [dict(TOOLS[0], function={
                                           **TOOLS[0]['function'], 'description': 'Read only.'}), TOOLS[1]])]:
                    variant = replace(cache(False)[0].change(tools=changed), label=label)
                    self.execute(label, route, [variant], keys=[tickets[0]])
        values = []
        for arm in order:
            candidate = arm == 'B'
            if kind == 'burst':
                result, _ = self.execute('parallel-http' if candidate else 'single-caller',
                                          route, probes, candidate)
                values.append(result['wall_seconds'])
            else:
                result, _ = self.execute('ticket-hit' if candidate else 'full-render', route,
                                          cache(True) if candidate else probes, True,
                                          tickets if candidate else None)
                values.append(sum(r['timings']['render_ms'] + r['timings']['tokenize_ms']
                                  for r in result['rows']))
        ratio = None
        if min(values) > 0 and not self.offline:
            a_mean = statistics.mean(v for v, arm in zip(values, order) if arm == 'A')
            b_mean = statistics.mean(v for v, arm in zip(values, order) if arm == 'B')
            ratio = a_mean/b_mean
        self.blocks.append(dict(kind=kind, clients=n, block=block, route=route, order=order,
                                values=values, control_over_candidate=ratio,
                                unit='s HTTP wall' if kind == 'burst' else 'ms render + tokenize'))
        if kind == 'burst':
            self.execute('stream-audit', route, probes, True, stream=True)

    def test_tools(self, route):
        rejects = []
        for p in tools(self.a.tool_budget):
            for arm in (p, p.anthropic()):
                if p.label == 'none':
                    frame=self.client.cool()
                    started=time.monotonic()
                    offset = self.client.log.stat().st_size
                    with self.dispatched(route,frame,started,'decline') as journal:
                        rejects.append(refuse(self.ports[route], route, self.a.ctx,
                                              arm.change(tool_retries=1), self.strict,journal['observations']))
                        rejects[-1].update(admission_time(frame,started,time.monotonic()))
                        journal['phase']='decline-native'
                        self.client.report['attempts'].append(rejects[-1])
                        with self.client.log.open('rb') as log:
                            log.seek(offset)
                            require(b'HY41V2' not in log.read(), 'invalid tool request reached native generation')
                for count in ((0,) if p.label == 'none' else (0, 1)):
                    self.execute(f'tool-retries-{count}', route, [arm.change(tool_retries=count)])
                    if self.a.phase in ('stream-tools','all'):
                        self.execute(f'tool-stream-retries-{count}', route,
                                     [arm.change(tool_retries=count)], stream=True)
        receipt(self.client, f'admission-{route}.json', rejects)

    def test_disconnect(self, route):
        fresh = make('after-disconnect', 0, self.a.budget, 'Explain Python integer arithmetic.')
        self.execute('pre-disconnect', route, [fresh])
        p = make('cancel', 0, 512, 'Write a very long numbered list of Python idioms with explanations.')
        self.execute('disconnect', route, [p], stream=True, cancel=True)

    def run(self):
        a = self.a
        routes = ['direct', 'router'] if a.route == 'both' else [a.route]
        sources = [*sorted(HERE.glob('*.py')), HERE.parent / 'live.py', HY / 'determinism' / 'compare.py',
                   HY / 'determinism' / 'cases.py', ROOT / 'vegajet-run', ROOT / 'tools/vegajet_router.py',
                   self.profiles]
        receipt(self.client, 'protocol-plan.json', dict(phase=a.phase, pairs=a.blocks, clients=a.widths,
              route=a.route, ctx=a.ctx, reset=a.reset, trace=a.trace, stock=not a.overlay,
              native_arm=self.arm,
              seed=a.seed, offset=a.offset, output_budget=a.budget, tool_budget=a.tool_budget,
              scope='OFFLINE FIXTURE' if self.offline else 'TP3 serialized HY41 HTTP',
              source_sha256={str(path): sha(path) for path in sources}))
        binding = attached(self.client, self.profiles, self.strict) if 'router' in routes else nullcontext()
        with binding as port:
            self.ports = dict(direct=self.client.port, router=port)
            for phase in ('burst', 'template'):
                if a.phase not in ('all', phase):
                    continue
                for n in a.widths:
                    initial = self.rng.randrange(2)
                    for block in range(a.offset, a.offset+a.blocks):
                        order = ('ABA', 'BAB')[(initial+block) % 2]
                        self.rng.shuffle(routes)
                        for route in routes:
                            self.bracket(phase, n, block, route, order)
            for phase, test in [('tools', self.test_tools), ('cancel', self.test_disconnect)]:
                if a.phase in ('all', phase) or (phase=='tools' and a.phase=='stream-tools'):
                    for route in routes:
                        test(route)
        self.client.cool()
        receipt(self.client, 'native-commitments.json', self.commits)
        if not self.offline:
            receipt(self.client, 'latency.json', list(metrics(self.rows)))
        self.client.report['protocol'] = self.summary()
        receipt(self.client, 'protocol.json', self.client.report['protocol'])
        self.frozen_report = self.credit()
        self.final_check(self.client.log.read_text(errors='replace'),interim=True)

    def summary(self):
        cells = {}
        for block in self.blocks:
            key = (block['kind'], block['route'], block['clients'])
            cells.setdefault(key, []).append(block['control_over_candidate'])
        ratios = []
        for (kind, route, clients), vals in cells.items():
            entry = dict(phase=kind, route=route, clients=clients, blocks=len(vals))
            if all(vals):
                entry.update(median=statistics.median(vals))
                if len(vals) >= 3:
                    dist = sorted(statistics.median(self.rng.choices(vals, k=len(vals))) for _ in range(10000))
                    entry.update(interval95=[dist[249], dist[9749]])
            ratios.append(entry)
        exact = bool(self.client.report['pairs']) and all(p['exact'] for p in self.client.report['pairs'])
        observations = [r for r in self.rows if r.get('task_ok') is not None]
        return dict(scope='OFFLINE FIXTURE' if self.offline else 'TP3 serialized HTTP diagnostic',
                    promotion=False, active_slots=1, gpu_concurrency_certified=False,
                    calls_executed=0, unique_call_ids=len(self.ids), requests=len(self.rows),
                    observed_streams=len(self.stream_ids),
                    streamed_tool_requests=sum(r['stream'] for r in observations),
                    tool_requests=len(observations), tool_expected_matches=sum(r['task_ok'] for r in observations),
                    invalid_outputs=sum(r.get('rejected', False) for r in self.rows),
                    parity_checks=len(self.client.report['pairs']), exact=exact,
                    canceled=sum(r['cancelled'] for r in self.rows), blocks=self.blocks, ratios=ratios)


def options():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--live', action='store_true', required=True, help='use the normal project preflight and lease')
    p.add_argument('--pin', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--ctx', type=int, choices=[262144, 524288, 1048576], required=True)
    p.add_argument('--seconds', type=int, required=True)
    p.add_argument('--overlay', action='store_true')
    p.add_argument('--reset', action='store_true')
    p.add_argument('--trace', type=int, choices=(1, 2), default=1)
    p.add_argument('--phase', choices=('burst', 'template', 'tools', 'stream-tools', 'cancel', 'all'), required=True)
    p.add_argument('--route', choices=('direct', 'router', 'both'), default='both')
    p.add_argument('--widths', type=int, nargs='+', choices=(1, 2, 4, 8), default=[1, 2, 4, 8])
    p.add_argument('--blocks', type=int, default=3)
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--seed', type=int, default=1229)
    p.add_argument('--budget', type=int, default=24)
    p.add_argument('--tool-budget', type=int, default=192)
    p.set_defaults(stage='protocol', prefix_ram=False)
    a = p.parse_args()
    require(a.reset, 'repeated campaigns require the padding fix')
    require(a.blocks >= 1 and a.offset >= 0 and len(set(a.widths)) == len(a.widths)
            and 1 <= a.budget <= 512 and 1 <= a.tool_budget <= 1024, 'invalid batch settings')
    return a


def main():
    a = options()
    a.sources = [*sorted(HERE.glob('*.py')), ROOT / 'vegajet-run', ROOT / 'tools/vegajet_router.py',
                 ROOT / 'engines/engines.json', live.PACK / 'engines/vegajet_profiles.json',
                 HERE.parent/'proposals.py',HY/'determinism/cancel/strict.py',live.BUILD/'arm.txt']
    pack_identity.checked(a.pin,live.PACK,marked=a.phase in ('cancel','all'))
    require((live.BUILD/'hy41_text.py').read_bytes()==pack_identity.numeric.hardened(HY/'hy41_text.py'),
            'sealed HTTP serializer differs')
    for name in ('hy41_serve.py', 'hy41_messages.py', 'chat_template.jinja'):
        require(sha(live.BUILD / name) == sha(HY / name), 'sealed HTTP source differs: ' + name)
    require((live.BUILD / 'chat_normalize.so').is_file(), 'missing sealed Spine bridge')
    # Tokenizer construction can exceed the 750 ms maximum age of the final
    # temperature sample. Prepare on CPU before sampling, then recheck the
    # selected pack. initialize() still performs the full private preflight.
    renderer = Renderer(live.BUILD)
    renderer.messages._load()
    pack_identity.checked(a.pin,live.PACK,marked=a.phase in ('cancel','all'))
    client = live.initialize(a)
    campaign = Campaign(client, renderer, live.PACK / 'engines/vegajet_profiles.json')
    client.report['require_pairs'] = True
    with client.opened():
        campaign.run()
    return 0 if client.report['status'] == 'COLLECTED' and client.report['protocol']['exact'] else 1


if __name__ == '__main__':
    sys.exit(main())
