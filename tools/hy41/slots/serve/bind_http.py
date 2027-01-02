# SPDX-License-Identifier: AGPL-3.0-only
"""Bind a complete group of cold HTTP requests to the native Q8 serving ledger."""
import hashlib
import json
import math
import re
import struct
import ledger

need = ledger.need
exact = ledger.exact

def ordered_span(a, b):
    return type(a) is type(b) is int and 0 < a < b

def identity(body):
    need(type(body) is dict and type(body.get('timings')) is dict,
         'no response timing record')
    key = body['timings'].get('native_request')
    need(type(key) is str and re.fullmatch('[1-9][0-9]{11}', key), 'invalid private request')
    return int(key)

def admitted(frame, when):
    need(type(frame) is list and len(frame)==5 and all(type(n) is int for n in frame)
         and type(when) is int and 0<frame[0]<=65 and 0<frame[1]<=74 and
         0<frame[2]<=118 and frame[3]==0 and 0<frame[4]<=when<=frame[4]+750_000_000,
         'stale or hot individual dispatch')

def emitted(parser, tokenizer, ids, reason):
    p = parser(tokenizer, False)
    pieces = [piece for token in ids for piece in p.feed(token)]
    pieces.extend(p.end(reason))
    need(not p.calls, 'unexpected tool emission on raw control')
    return ''.join(text for kind, text in pieces if kind == 'content')

def bind_reply(body, native, trace, text, begin, end):
    """Compare visible wire and after-first timings to original native events.

    EOS is a native commitment. The HTTP convention excludes its ID, so a
    client timing derived from visible count may describe one fewer step.
    """
    need(ordered_span(begin, end) and begin <= native['accepted_ns'] <= native['end_ns'] <= end,
         'native request outside its own HTTP interval')
    need(set(body) == {'id','object','created','model','choices','usage','timings','token_ids'}
         and type(body['id']) is str and re.fullmatch('cmpl-[0-9a-f]{32}', body['id'])
         and type(body['created']) is int and body['created'] > 0
         and body['model'] == 'hy4.1-flash' and body['object'] == 'text_completion'
         and identity(body) == native['id'], 'unexpected private response')
    reason = trace['end']['reason']
    commits = [r['id'] for r in trace['rows']]
    need(reason == native['reason'] and reason in ('length','stop') and
         len(commits) == native['count'] == trace['end']['count'] and
         hashlib.sha256(struct.pack('<%dI'%len(commits), *commits)).hexdigest() == native['ids_sha256'],
         'different committed stream')
    eos = reason == 'stop'
    need(bool(commits) and (commits[-1] in ledger.STOP) == eos and
         not set(commits[:-1]).intersection(ledger.STOP), 'inconsistent raw end')
    ids = commits[:-1] if eos else commits
    need(exact(body['token_ids'], ids) and
         exact(body['choices'], [dict(index=0, text=text(ids,reason), finish_reason=reason)]),
         'raw wire ID, text or reason mismatch')
    n = native['prompt']
    visible = len(ids)
    need(exact(body['usage'], dict(prompt_tokens=n,completion_tokens=visible,total_tokens=n+visible,
               prompt_tokens_details=dict(cached_tokens=0))), 'wrong raw usage')
    tm = body['timings']
    prefill = (native['start_ns']-native['load_ns'])//1_000_000
    decode = native['decode_ns']/1e6
    expected = dict(native_request=str(native['id']), reused_tokens=0, prompt_ms=prefill,
                    prefix_source='miss', rounds=native['rounds'], drafts_offered=0, drafts_taken=0,
                    decode_ms=decode)
    if prefill:
        expected['prompt_tokens_per_second'] = round(1000*n/prefill,1)
    if decode and visible > 1:
        expected['tokens_per_second'] = round(1000*(visible-1)/decode,1)
    for k, unit in (('queue_ms', .001), ('first_token_ms', .01)):
        v = tm.get(k)
        need(type(v) is float and math.isfinite(v) and 0 <= v <= (end-begin)/1e6+unit/2 and
             v == round(v, 3 if k=='queue_ms' else 2), 'invalid HTTP clock '+k)
        expected[k] = v
    need(exact(tm,expected), 'different native timing or raw counters')
    # The adapter starts its clock before enqueue, and records the first
    # token after receiving it from the owner. Its first-token and queue
    # values are rounded to 10 and 1 microseconds respectively.
    first = tm['first_token_ms']
    need(first+.005 >= max(prefill, tm['queue_ms']-.0005,
                           (native['first_sent_ns']-native['accepted_ns'])/1e6),
         'impossible HTTP first-token or queue time')
    return visible

def overlaps(groups, rows, proof, width, *, require_active=True):
    """One distinct simultaneous native cohort per submitted group.

    Never count queued HTTP time as decode. Use the common native passes,
    including their gaps, for the diagnostic aggregate. No task credit.
    """
    need(type(width) is int and width in (2,4) and type(groups) is list and groups and
         exact(proof['width'],width), 'invalid group layout')
    completed = set()
    summaries = []
    total_epochs = 0
    prev = proof['ready_ns']
    prior_turn = 0
    for group in groups:
        active = set(group['keys'])
        start, end = group['start_ns'], group['end_ns']
        need(ordered_span(start, end) and prev <= start and end <= proof['drain_ns'] and
             len(active) == len(group['keys']) == width and not completed.intersection(active),
             'overlapping groups or duplicate callers')
        need(active == set(range(ledger.FIRST+prior_turn,ledger.FIRST+prior_turn+width)),
             'wrong group of native keys')
        prior_turn += width
        openings, closings, hashes = [], [], set()
        for key in active:
            reply = rows[key]
            record = proof['requests'][str(key)]
            a, b = reply['start_ns'], reply['end_ns']
            admitted(group['temperature'],a)
            need(ordered_span(a,b) and start <= a <= record['accepted_ns'] < record['end_ns'] <= b <= end,
                 'HTTP interval does not cover native transaction')
            openings.append(a)
            closings.append(b)
            hashes.add(record['prompt_sha256'])
        need(len(hashes)==width and max(openings)<min(closings), 'nonindependent or serial callers')
        cohorts = [q for q in proof['common_runs'] if set(q['ids']) == active]
        need(len(cohorts) <= 1, 'discontinuous raw cohort')
        span, passes = 0, 0
        if cohorts:
            c, = cohorts
            need(ordered_span(c['begin_ns'],c['last_ns']) and max(openings) <= c['begin_ns'] and
                 c['last_ns'] <= min(closings) and c['steps'] > 0, 'common work outside intersection')
            span, passes = c['last_ns']-c['begin_ns'], c['steps']
        need(all(proof['requests'][str(key)]['full_width_steps']==passes for key in active),
             'misattributed native common work')
        need(not require_active or passes > 0, 'no complete joint native pass')
        total_epochs += passes
        summaries.append(dict(width=width, common_passes=passes, joint_commits=passes*width,
                              common_span_ns=span, group_span_ns=end-start,
                              http_overlap_ns=min(closings)-max(openings)))
        completed.update(active)
        prev = end
    need(completed==set(rows)=={int(k) for k in proof['requests']} and
         total_epochs==proof['full_steps'], 'unaccounted native work')
    return summaries


# Bounds apply only to the pinned A4 raw, two-wave HTTP diagnostic.
_NS = 10**9
# Match attest.clocks at each epoch sample. Keep the two clock domains
# separate. time.time() can shift relative to CLOCK_MONOTONIC between reads.
_EPOCH_SLOP = 100_000_000


def _queue_window(ms):
    """Integer ns that the sealed writer can round to this millisecond value."""
    need(type(ms) is float and 0 <= ms <= 900_000 and ms == round(ms, 3)
         and math.copysign(1., ms) > 0, 'noncanonical queue duration')
    center = round(ms * 1_000_000)
    lo, hi = max(0, center-500), center+500
    # Round trips matter at x.xxx5 ties in Python binary64.
    if round(lo / 1e6, 3) != ms:
        lo += 1
    if round(hi / 1e6, 3) != ms:
        hi -= 1
    return lo, hi


def _possible(edges):
    """Solve the joint difference constraints b - a <= limit, in ns."""
    # At most eight calls and five clocks each. All distances are relative
    # to the same arbitrary zero. A negative cycle is a contradiction.
    values = {v: 0 for a,b,_ in edges for v in (a,b)}
    for _ in values:
        changed = False
        for a,b,limit in edges:
            if values[b] > values[a]+limit:
                values[b] = values[a]+limit
                changed = True
        if not changed:
            return True
    return False


def handler_clocks(rows, proof, origin):
    """Require one causal ordering of the adapter timestamps and native accepts."""
    need(type(origin) is int and proof['width'] in (2,4) and
         len(rows) == 2*proof['width'] and
         set(rows) == set(range(ledger.FIRST, ledger.FIRST+len(rows))),
         'wrong bounded HTTP clock roster')
    edges = []
    def bounds(a, b, low, high):
        edges.extend(((a,b,high), (b,a,-low)))
    previous = None
    for key in sorted(rows):
        item = rows[key]
        body = item['body']
        tm = body['timings']
        native = proof['requests'][str(key)]
        s, e = item['start_ns'], item['end_ns']
        accept, sent = native['accepted_ns'], native['first_sent_ns']
        need(ordered_span(s,e) and s <= accept <= sent <= e and
             type(body['created']) is int and body['created'] > 0,
             'missing first native delivery window')
        qlo, qhi = _queue_window(tm['queue_ms'])
        first = tm['first_token_ms']
        need(type(first) is float and 0 <= first <= 900_000 and first == round(first,2)
             and math.copysign(1., first) > 0, 'noncanonical first-token duration')
        head = round(first*1e6)
        second = body['created']*_NS - origin
        # The producer reads the full request before t0. t0 and first are
        # wall readings. q and d bracket the request writer on the monotonic
        # clock, and f is the monotonic instant at which the first TOK is read.
        t0,q,d,f,wall_first = [(key,i) for i in range(5)]
        bounds(None,t0,second,second+_NS)
        bounds(None,q,s,accept)
        bounds(None,f,sent,e)
        bounds(q,d,qlo,qhi)
        edges.extend(((t0,None,_EPOCH_SLOP-s), (q,t0,_EPOCH_SLOP), (f,d,0)))
        bounds(f,wall_first,-_EPOCH_SLOP,_EPOCH_SLOP)
        # 0.01 ms rounding plus two ns for conversion of wall floats to
        # integer ns. There is no assumed bound on handler scheduling delay.
        bounds(t0,wall_first,head-5002,head+5002)
        if previous is not None:
            # independent.py assigns IDs and records queue_ms under the
            # same lock. Own ACCEPT can race the writer timestamp. The
            # next native ID cannot be sent or accepted until it releases.
            edges.extend(((None,previous,accept),(d,previous,0)))
        previous = d
    need(_possible(edges), 'inconsistent private handler clocks')


def _encoded(item, expected):
    """The pinned response producer uses json.dumps with this field order."""
    raw = json.dumps(expected, ensure_ascii=False, allow_nan=False).encode()
    want = dict(status=200, version=11, content_type='application/json', length=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(), raw=raw.decode())
    need(exact(item['wire'],want), 'noncanonical handler response bytes')


def handler_delivery(r, rows, proof):
    """Bind the raw A4 reply format, UUIDs, startup epoch and idle status."""
    origin = r['client_started_epoch_ns']-r['client_started_ns']
    handler_clocks(rows,proof,origin)
    last = {}
    for key,item in rows.items():
        b = item['body']
        need(re.fullmatch(r'cmpl-[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}',b['id']),
             'non-v4 private response ID')
        tm = b['timings']
        order = ('queue_ms','native_request','reused_tokens','prompt_ms','prefix_source','rounds',
                 'drafts_offered','drafts_taken','decode_ms','first_token_ms','tokens_per_second',
                 'prompt_tokens_per_second')
        timing = {k:tm[k] for k in order if k in tm}
        use = b['usage']
        usage = dict(prompt_tokens=use['prompt_tokens'], completion_tokens=use['completion_tokens'],
                     total_tokens=use['total_tokens'], prompt_tokens_details=dict(cached_tokens=0))
        c, = b['choices']
        choices = [dict(index=0, text=c['text'], finish_reason=c['finish_reason'])]
        expected = dict(id=b['id'], object='text_completion', created=b['created'],
                        model='hy4.1-flash', choices=choices, usage=usage, timings=timing,
                        token_ids=b['token_ids'])
        need(exact(b,expected), 'changed producer reply')
        _encoded(item,expected)
        last[str(key)] = dict(prompt_tokens=usage['prompt_tokens'],
                              completion_tokens=usage['completion_tokens'], **timing)
    # The server assigns UP once, before native launch. The models endpoint
    # returns int(UP). Every /health uptime must permit that same UP.
    reads = r['status_reads']
    model = json.loads(reads[1]['wire']['raw'])
    created = model['data'][0]['created']
    need(type(created) is int and created > 0 and reads[1]['path']=='/v1/models',
         'missing adapter startup epoch')
    _encoded(reads[1],dict(object='list',data=[dict(id='hy4.1-flash',object='model',created=created,
                   owned_by='vegajet',context_length=262144,max_model_len=262144)]))
    second = created*_NS-origin
    low = max(second,r['child_launch']['before_ns']-_EPOCH_SLOP)
    high = min(second+_NS,proof['ready_ns']+_EPOCH_SLOP)
    first,second_wave = r['attempts']
    completed = {str(k) for k in first['keys']}
    ended = max(proof['requests'][k]['end_ns'] for k in completed)
    prior = None
    for i,read in enumerate(reads):
        if i==1:
            continue
        data = json.loads(read['wire']['raw'])
        uptime = data['up_seconds']
        need(read['path']=='/health' and type(uptime) is int and 0 <= uptime <= 901,
             'invalid handler uptime')
        low = max(low,read['start_ns']-_EPOCH_SLOP-(uptime+1)*_NS-2)
        high = min(high,read['end_ns']+_EPOCH_SLOP-uptime*_NS+2)
        need(low <= high, 'inconsistent adapter startup and uptime')
        result = {}
        if read['start_ns'] >= first['end_ns']:
            # E.last is assigned after native END but before returning the
            # reply. The order of completion at the clients may differ.
            k = data['last'].get('native_request')
            need(k in completed and rows[int(k)]['end_ns'] >= ended and
                 (prior is None or k==prior) and read['end_ns'] <= second_wave['start_ns'],
                 'foreign or impossible last completion')
            prior = k
            result = last[k]
        _encoded(read,dict(status='ok', model='hy4.1-flash', context=262144,
                     active_slots=proof['width'], parked_slots=0, inflight=0,
                     target_only=True, weights='stock', waiting=0, temperature=data['temperature'],
                     last=result, up_seconds=uptime))
