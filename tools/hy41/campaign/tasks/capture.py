# SPDX-License-Identifier: AGPL-3.0-only
"""Evidence on top of the frozen trusted warm loopback transport. No alternate sampler."""
import json
import math
import time
from common import (canonical, digest, fingerprint, live, localhost, paired, require, text as serializer,
                    weight_kind, weight_scope)
from cancel.strict import parse_line, read_trace
import proposals
import admissions
import transport_guard
from measure import bind_counter, counters, trace_slice
from regrade import TRANSPORT, rejection


class ObservedSession(localhost.Session):
    def __init__(self, owner, deadline):
        super().__init__(owner.port, owner.tok, owner.chat, deadline)
        self.owner = owner

    def dispatch(self):
        if self.dispatched:
            raise RuntimeError('duplicate task submission')
        self.dispatched=True
        self.phase='http-exchange'

    def complete(self, request, ids, deadline):
        sha, tag = fingerprint(tuple(ids))
        self.current = dict(input=tag, ids_sha256=digest(ids), binary_sha256=sha, prompt=len(ids),
                            budget=request['max_tokens'], request_sha256=digest(request),
                            router_wait=('unavailable in frozen transport' if self.owner.client.a.route=='router'
                                         else 'direct'),
                            history_sha256=digest(request['messages']), history_bytes=len(canonical(request['messages'])),
                            via=self.owner.client.a.route, received=False, error=None)
        self.dispatched=False
        self.phase='before-dispatch'
        start = time.monotonic_ns()
        try:
            msg = transport_guard.complete(self,request,ids,deadline)
            if not self.dispatched:
                raise RuntimeError('unobserved task submission')
            return msg
        except (ValueError, TypeError, RecursionError, OSError) as exc:
            if hasattr(exc,'deadline_collision'):
                self.current['deadline_collision']=exc.deadline_collision
            self.current['error'] = ('invalid_tool_output' if str(exc) == 'invalid tool output'
                                     else type(exc).__name__)
            raise
        except BaseException as exc:
            # Keep failure provenance private and typed. A transport assertion
            # must reach the collector without being scored as model output.
            self.current.update(error=type(exc).__name__,failure_phase=self.phase)
            raise
        finally:
            end = time.monotonic_ns()
            self.current['session_wall_s'] = (end-start)/1e9
            if self.dispatched:
                self.owner.events.append(self.current)
                self.owner.queries.append(request)
                self.owner.samples.append([start,end])
            else:
                self.owner.undispatched=dict(self.current,begin_ns=start,end_ns=end,
                                              deadline=min(deadline,self.deadline),
                                              dispatched=False)

    def normalize(self, reply, body, count, text):
        self.phase='response-binding'
        try:
            transport_guard.bound(reply,body,count,text)
        except Exception:
            self.current.update(response_sha256=digest(reply),expected_prompt=count,
                                response_prompt=reply['usage']['prompt_tokens'])
            raise
        self.phase='normalization'
        output = reply['token_ids']
        fields = {'drafts_offered', 'drafts_taken', 'rounds', 'queue_ms', 'first_token_ms', 'prompt_ms',
                  'decode_ms', 'render_ms', 'tokenize_ms', 'rendered_prompt_bytes', 'reused_tokens',
                  'tool_retries', 'retry_discarded_tokens', 'template_tokens_reused'}
        timings = {k:v for k,v in reply['timings'].items() if k in fields and
                   type(v) in (int,float) and math.isfinite(v) and v >= 0}
        require(reply['timings']['prefix_source'] == 'miss', 'unexpected cache hit')
        timings['prefix_source'] = 'miss'
        self.current.update(received=True, output_tokens=len(output), output_ids_sha256=digest(output),
                            route='chat' if 'messages' in body else 'raw',
                            wire_payload_bytes=len(json.dumps(
                                body, ensure_ascii=False, allow_nan=False).encode()),
                            render_sha256=paired.digest(text.encode()), timings=timings)
        normalize=transport_guard.bind(localhost.Session.normalize,Parser=serializer.Parser)
        msg=normalize(self,reply,body,count,text)
        # Preserve answer commitments even when the frozen absolute-deadline
        # check immediately following normalization returns a zero-credit timeout.
        self.current.update(finish=msg['finish'], tool_count=len(msg['calls']),
                            calls_sha256=digest(msg['calls']), reasoning_tokens=msg['reason_tokens'],
                            content_sha256=paired.digest(msg['content'].encode()))
        return msg


class Bound:
    """One exact endpoint binding, one weight arm, zero automatic retries."""
    @staticmethod
    def prepare(tokenizer):
        # Replay against independent state. Reusing the renderer's tokenizer here
        # would prewarm its BPE cache and bias the T04 control.
        tok=localhost.Tokenizer(tokenizer)
        return tok,localhost.Chat(tokenizer=tok)

    def __init__(self,client,renderer,identity,prepared):
        self.client, self.renderer = client, renderer
        self.port = client.port
        self.tok,self.chat=prepared
        require(self.tok is not renderer.tok and not self.tok.known and not renderer.tok.known,
                'task tokenizer state must start independent and cold')
        self.identity = identity
        self.events = []
        self.native = []
        self.queries = []
        self.samples = []
        self.admission = None
        self.undispatched = None
        self.stops = {renderer.tok.special['<｜hy_' + tag + ':opensource｜>'] for tag in ('start', 'end')}

    def begin(self, *, cold, overlay, deadline):
        expect_cold=self.client.a.cold or ('natural' in self.identity and not self.client.report['attempts'])
        if cold is not expect_cold or self.client.a.overlay != overlay or self.client.server.poll() is not None:
            raise RuntimeError('wrong endpoint or weight arm')
        if cold:
            require(not self.client.report['attempts'], 'one task per cold launch')
            deadline = min(deadline,self.client.started+paired.LIMITS['seconds'])
        if (self.port != self.client.port) != (self.client.a.route == 'router'):
            raise RuntimeError('wrong task dispatch route')
        try:
            h = localhost.exchange(self.client.port, '/health', deadline)
            frame = live.clean_health(h, self.client.a)
            self.admission = admissions.observed(frame,time.monotonic_ns())
            require(not frame[3] and all(type(h[k]) is int for k in ('active_slots','waiting','parked_slots'))
                    and not h['waiting'] and not h['parked_slots'], 'busy or incompatible endpoint')
        except (ValueError, KeyError, TypeError, RecursionError) as exc:
            # paired.trial scores ValueError as invalid model output. A failed
            # health or identity check must halt the whole collection.
            raise RuntimeError('invalid endpoint health') from exc
        return ObservedSession(self, deadline)

    def verify_launch(self):
        c = self.client
        cmd = c.report['launch']['command']
        hashes = self.identity['identities']
        require(c.report['launch']['host'] == hashes['build'] and c.report['pack'] == self.identity['sealed']
                and c.report['stock'] is (not c.a.overlay) and ('--stock' in cmd) is (not c.a.overlay)
                and cmd[3:5] == ['serve', 'hy41'] and cmd[cmd.index('--port')+1] == str(c.port)
                and cmd[cmd.index('--ctx')+1] == str(paired.LIMITS['context'])
                and cmd[cmd.index('--trace-committed')+1] == str(c.a.trace)
                and ('--reset-far-padding' in cmd) is c.a.reset
                and self.renderer.identity == (hashes['tokenizer'],hashes['template']), 'wrong launch identity')

    def reconcile(self, row, log):
        traces = list(records(log,self.identity['proposal_arm']))
        turns=row['turns'][:-1] if row.get('deadline_class')=='render' or self.undispatched else row['turns']
        require(len(self.events) == len(turns) == len(traces), 'unmatched task turns')
        for obs, stats, native, query in zip(self.events, turns, traces, self.queries, strict=True):
            attempted(row,obs,native)
            begin, end, rows = native['begin'], native['end'], native['rows']
            for key, value in dict(input=obs['input'], prompt=obs['prompt'], budget=obs['budget'],
                                   context=paired.LIMITS['context'], cache='off', drafts=1, kv=8,
                                   source='miss', reused=0, reset=int(self.client.a.reset),
                                   detail=int(self.client.a.trace == 2)).items():
                require(begin[key] == value, 'different task trace setting ' + key)
            require(obs['ids_sha256'] == stats['ids_sha256'] and obs['prompt'] == stats['prompt_tokens']
                    and obs['history_bytes'] == stats['history_bytes'], 'different rendered history')
            ids = [r['id'] for r in rows]
            eos = ids.pop() if ids and ids[-1] in self.stops else None
            require((eos is not None) == (end['reason'] == 'stop') and not self.stops.intersection(ids),
                    'incorrect terminal token')
            if obs['received']:
                require(obs['output_ids_sha256'] == digest(ids) and obs['output_tokens'] == len(ids)
                        and obs['render_sha256'] == stats['render_sha256'], 'task raw ID or wire mismatch')
                tm = obs['timings']
                transport_guard.policy(tm)
                require(all(type(tm[key]) is int for key in ('drafts_taken','drafts_offered','reused_tokens'))
                        and tm['drafts_taken'] == end['taken'] and tm['drafts_offered'] == end['offered']
                        and not tm['reused_tokens'] and tm['prefix_source'] == 'miss'
                        and not tm.get('tool_retries', 0) and not tm.get('retry_discarded_tokens', 0)
                        and not tm.get('template_tokens_reused', 0), 'task draft or cache mismatch')
                proposals.validate(native,tm,native['counter'],self.identity['proposal_arm'])
            if not obs['error'] or row.get('deadline_class')=='session':
                require(end['reason'] == ('stop' if obs['finish'] == 'tool_calls' else obs['finish']),
                        'task finish mismatch')
            else:
                require(not row['solved'] and row['status'] in ('invalid','timeout','transport'),
                        'rejected turn credited')
                if obs['error'] not in (*TRANSPORT,'TimeoutError'):
                    rejection(self.tok,query,ids,end['reason'],obs['error'],obs['received'])
            obs.update(native_case=native['case'], native_tokens=len(ids), eos=eos,
                       proposals=native['proposal_counts'], copy_sha256=native['copy_sha256'],
                       native_ids_sha256=digest(ids), native_end=end, rank_sha256=digest(rows),
                       diagnostic_sha256=native['diagnostic_sha256'], event_sha256=native['event_sha256'])
            self.native.append((native['case'], native['event_sha256'], native['copy_sha256']))
        self.client.trace_count += len(traces)
        row['observations'] = self.events
        row['answer_sha256'] = self.events[-1]['content_sha256'] if row['final'] else None
        row['native_generated'] = sum(x['native_tokens'] for x in self.events)
        row['discarded'] = row['native_generated'] - row['generated']
        require(0 <= row['discarded'] and row['native_generated'] <= paired.LIMITS['tokens'],
                'unaccounted task output')
        self.events = []
        self.queries = []
        return row

    def final_check(self, log):
        fresh = [(r['case'], r['event_sha256'], r['copy_sha256']) for r in records(log,self.identity['proposal_arm'])]
        require(fresh and fresh == self.native and len(fresh) == self.client.trace_count,
                'task trace changed, order mismatch or extra traffic')
        weights(log,self.identity,self.client.a.overlay)
        return len(fresh)


def weights(log, identity, overlay):
    lines = [line for line in log.splitlines() if 'OVERLAY' in line]
    if not overlay:
        require(not lines, 'stock endpoint loaded an overlay')
        return
    weight_scope(identity)
    layout=identity['overlay_layout']
    kind=weight_kind(identity['sealed'],False)
    expected=3783942144 if kind=='q08-full' else 3232665600
    require(layout['bytes']==expected and layout['tensors']==339 and
            lines==[line.decode('ascii') for line in live.attest.OVERLAYS[kind]],
            'missing or conflicting verified overlay coverage')


def attempted(row,obs,native):
    if not native['rows']:
        require(native['end']==dict(count=0,reason='cancelled',offered=0,taken=0)
                and native.get('prefill_cancel') and not obs['received'] and obs['error']
                and not row['solved'] and row['status'] in ('timeout','transport')
                and native['proposal_counts'] is None, 'ineligible zero-commit event')


def audit_events(rows, log, identity, *, offline=False):
    """Reconstruct every stored native commitment independently of the live callback."""
    events = [obs for row in rows for obs in row['observations']]
    arm = identity['proposal_arm']
    require(events, 'no archived generations')
    settings_arms = {r['settings']['overlay'] for r in rows}
    require(len(settings_arms)==1,'mixed stock and overlay')
    weights(log,identity,next(iter(settings_arms)))
    for (row,obs), tr in zip(((r,o) for r in rows for o in r['observations']),records(log,arm),strict=True):
        attempted(row,obs,tr)
        require(obs['router_wait']==('unavailable in frozen transport' if identity['route']=='router'
                                     else 'direct'),'unfounded router queue claim')
        require(not tr.get('prefill_cancel') or offline or identity['marked_prefill'],
                'prefill cancellation unsupported by this sealed host')
        require(tr['case'] == obs['native_case'] and tr['event_sha256'] == obs['event_sha256']
                and tr['copy_sha256'] == obs['copy_sha256']
                and canonical(tr['proposal_counts']) == canonical(obs['proposals'])
                and tr['diagnostic_sha256'] == obs['diagnostic_sha256']
                and digest(tr['rows']) == obs['rank_sha256']
                and canonical(tr['end']) == canonical(obs['native_end']), 'native receipt mismatch')
        ids = [r['id'] for r in tr['rows']]
        if obs['eos'] is not None:
            require(ids and obs['eos'] == ids.pop() and tr['end']['reason'] == 'stop', 'wrong stop ID')
        require(obs['native_ids_sha256'] == digest(ids) and obs['native_tokens'] == len(ids)
                and ((tr['end']['reason'] == 'stop') == (obs['eos'] is not None))
                and tr['begin']['input'] == obs['input'] and tr['begin']['prompt'] == obs['prompt']
                and tr['begin']['budget'] == obs['budget'], 'task wire/case drift')
        settings = dict(cache='off', drafts=1, kv=8, source='miss', reused=0,
                        context=identity['limits']['context'],reset=int(identity['reset']),
                        detail=int(identity['trace']==2))
        require(all(tr['begin'][k]==v for k,v in settings.items()),'wrong archived trace policy')
        if obs['received']:
            require(obs['output_ids_sha256'] == obs['native_ids_sha256']
                    and obs['output_tokens'] == len(ids), 'replayed output changed')
            tm = obs['timings']
            transport_guard.policy(tm)
            require(type(tm.get('queue_ms')) in (int,float) and math.isfinite(tm['queue_ms'])
                    and 0<=tm['queue_ms']<=obs['session_wall_s']*1000+.001,
                    'missing or impossible held-out engine queue')
            proposals.validate(tr,tm,tr['counter'],arm)
            require(tm['prefix_source']=='miss' and tm['reused_tokens']==0
                    and not tm.get('tool_retries') and not tm.get('retry_discarded_tokens')
                    and not tm.get('template_tokens_reused'), 'cached or retried task')
    return len(events)


def records(log, arm):
    """Separate copied offers from neural draft offers for each completed turn."""
    copies = counters(log)
    for row in parse(log):
        counter = copies.pop(row['case'],None)
        bind_counter(row,counter,arm,failed_prefill=bool(row.get('prefill_cancel')))
        yield row
    require(not copies, 'unaccounted proposal counter')


def parse(log):
    """Retain a real cancelled END as failure evidence. Never reclassify it as EOS."""
    seen = set()
    active = None
    for line in log.splitlines(True):
        if 'HY41V2' not in line:
            continue
        require(line.endswith('\n'), 'truncated trace')
        kind, data = parse_line(line)
        name = data.pop('case')
        if kind == 'BEGIN':
            require(active is None and name not in seen, 'unexpected extra generation')
            active, lines, rows, begin, state = name, [], [], data, []
            seen.add(name)
        require(active and name == active, 'unknown native task')
        lines.append(line)
        if kind == 'ROW':
            require(data['at'] == begin['prompt']+len(rows), 'wrong commit position')
            rows.append(data)
        elif kind in ('READER', 'SELECT', 'TILE', 'PREFILL_CANCEL'):
            state.append((kind, data))
        if kind == 'END':
            record = read_trace(lines,prefill=True,cancelled=True)[name]
            if data['reason']=='cancelled':
                # This lane pins @k4, miss-only, and the 512-token reader.
                # The shared parser also supports other arm geometries.
                require(len(rows)>1 or data['offered']==0,
                        'draft offers before first verification')
                if not rows:
                    marker=record['cancel']
                    groups=begin['prompt']-begin['reused']<512
                    require((marker['phase']=='groups')==groups and
                            (marker['phase']!='reader' or marker['at']%128==0) and
                            (not groups or marker['at']%4==0),
                            'cancellation outside native prefill boundaries')
            if rows:
                require((record['reader'] is not None) == (begin['prompt'] >= 512),
                        'missing or unexpected prompt reader')
            yield dict(case=name, event_sha256=paired.digest(''.join(lines).encode()),
                       diagnostic_sha256=digest(state), begin=begin, rows=rows, end=data,
                       prefill_cancel=record.get('cancel'))
            active = None
    require(active is None, 'incomplete native task')
