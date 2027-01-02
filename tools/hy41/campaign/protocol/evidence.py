# SPDX-License-Identifier: AGPL-3.0-only
"""Strictly reconcile the guarded native trace, adapter response and local parser."""
import math
import re
import hashlib
from workload import CHAT, MESSAGES, canonical, digest
from compare import compare, parse_line, read_trace, require
from cancel.strict import read_trace as cancelled_trace
from measure import bind_counter, counters, proposals


def traces_since(log, offset, allow_cancel=False, arm=None):
    """Parse a fully drained slice. Cancellations are never passed off as complete traces."""
    with log.open('rb') as src:
        src.seek(offset)
        chunk = src.read()
    return parse_traces(chunk.decode('utf-8', 'replace'), allow_cancel, arm)


def parse_traces(text, allow_cancel, arm=None):
    found, active, lines = {}, None, []
    for line in text.splitlines(keepends=True):
        if 'HY41V2' not in line:
            continue
        require(line.endswith('\n'), 'partial trace record')
        event, row = parse_line(line)
        name = row.pop('case')
        if event == 'BEGIN':
            require(active is None and name not in found, 'overlapping or repeated native request')
            active, lines = name, [line]
            begin, committed = row, []
            continue
        require(active is not None and name == active, 'foreign native event')
        lines.append(line)
        if event == 'ROW':
            require(row['at'] == begin['prompt'] + len(committed), 'wrong absolute position')
            committed.append(row)
        if event == 'END':
            if row['reason'] == 'cancelled':
                require(allow_cancel and len(committed) == row['count'] <= begin['budget']
                        and row['offered'] == row['taken'] == 0, 'unexpected or malformed cancellation')
                found[name] = cancelled_trace(lines,cancelled=True)[name]
                found[name]['cancelled'] = True
            else:
                found.update(read_trace(lines))
            found[name]['event_sha256'] = hashlib.sha256(''.join(lines).encode()).hexdigest()
            active = None
    require(active is None and found, 'missing or incomplete trace')
    if arm is not None:
        counts = counters(text)
        for key,row in found.items():
            bind_counter(row,counts.pop(key,None),arm)
            require((row['reader'] is not None)==(row['begin']['prompt']>=512), 'reader observation changed')
        require(not counts, 'unaccounted proposal counter')
    return found


def commitments(traces, stops):
    for case, trace in traces.items():
        ids = [row['id'] for row in trace['rows']]
        eos = ids.pop() if ids and ids[-1] in stops else None
        yield dict(native_case=case, ids=ids, eos=eos, begin=trace['begin'], end=trace['end'],
                   copy_sha256=trace.get('copy_sha256'),proposals=trace.get('proposal_counts'),
                   event_sha256=trace['event_sha256'], ranks_sha256=digest(trace['rows']))


def replay_attempt(renderer, probe, trace, *, disconnect=None):
    """Derive eligibility and rejection from native output, including discarded attempts."""
    end = trace['end']['reason']
    ids = [row['id'] for row in trace['rows']]
    stopped = bool(ids and ids[-1] in renderer.stops)
    require(stopped == (end=='stop'),'terminal ID and stop reason disagree')
    if stopped:
        ids.pop()
    require(not renderer.stops.intersection(ids),'interior stop ID')
    parser = renderer.parser(probe)
    answer = dict(content='',reasoning='')
    prefix = []
    first = None
    try:
        for token in ids:
            for kind,piece in parser.feed(token):
                answer[kind] += piece
                if piece:
                    prefix.append([kind,piece])
                if piece and first is None:
                    first = digest(['reasoning_content' if kind=='reasoning' else kind,piece])
    except renderer.text.ToolError:
        require(disconnect is None and not parser.calls,'invalid publication before parser failure')
        return ids,None,prefix
    if disconnect is not None:
        require(first and disconnect==first and end=='cancelled' and not parser.calls,
                'delivered cancellation prefix differs from native output')
        return ids,None,prefix
    require(end!='cancelled','non-parser cancellation')
    try:
        for kind,piece in parser.end(end):
            if kind!='tool':
                answer[kind] += piece
    except renderer.text.ToolError:
        require(not parser.calls,'partial calls survived parser rejection')
        return ids,None,prefix
    calls = [(c['function']['name'], renderer.text.strict_json(c['function']['arguments']))
             for c in parser.calls]
    return ids,(answer,calls),prefix


def associate(records, probes, traces, renderer, args):
    """Distinct input commitments align concurrent callers independent of lock order."""
    pending = dict(traces)
    by_input = {}
    for case, tr in traces.items():
        by_input.setdefault(tr['begin']['input'], []).append(case)
    require(len(records) == len(probes), 'lost HTTP response')
    for record, probe in zip(records, probes, strict=True):
        plan = renderer.plan(probe)
        def one(plan, budget):
            candidates = by_input.get(plan['input'], [])
            require(len(candidates) == 1, 'missing or ambiguous native input commitment')
            key = candidates[0]
            require(key in pending, 'native case claimed twice')
            tr = pending.pop(key)
            b = tr['begin']
            for field, value in dict(prompt=plan['prompt'], budget=budget, context=args.ctx, cache='off',
                                    reused=0, source='miss', drafts=0, reset=int(args.reset),
                                    detail=int(args.trace == 2), kv=8 if args.ctx == 262144 else 5).items():
                require(b[field] == value, 'trace mismatch ' + field)
            record['native'].append(dict(case=key, commits=len(tr['rows']), end=tr['end'],
                                          input=plan, ranks_sha256=digest(tr['rows']),
                                          state_sha256=digest([tr.get('reader'),sorted(tr.get('tiles',{}).items()),
                                                               sorted(tr.get('selections',{}).items())]),
                                          proposals=tr.get('proposal_counts'),
                                          copy_sha256=tr.get('copy_sha256')))
            return tr
        budget = probe.payload['max_tokens']
        record['native'] = []
        first = tr = one(plan, budget)
        if record.get('cancelled'):
            require(record['stream'] and record['stream_id'] and record['first_delta_sha256']
                    and next(iter(traces))==record['native'][0]['case'] and len(records)==2
                    and len(traces)==2 and len(tr['rows'])>0, 'unverified disconnect or drain ordering')
            replay_attempt(renderer,probe,tr,disconnect=record['first_delta_sha256'])
            record['commit_count'] = len(tr['rows'])
            yield tr
            continue
        visible, parsed, prefix = replay_attempt(renderer,probe,first)
        n = len(visible)
        if probe.payload.get('tool_retries') and parsed is None and n < budget:
            require(first['end']['reason']=='stop','retry requires a naturally terminated attempt')
            tr = one(renderer.plan(probe, True),budget-n)
            require(len(records)==1 and list(traces)==[x['case'] for x in record['native']],
                    'retry before original or interrupted retry batch')
            visible,parsed,prefix = replay_attempt(renderer,probe,tr)
        record['commit_count'] = sum(x['commits'] for x in record['native'])
        record['retry_tokens'] = n if tr is not first else 0
        if record.get('invalid_tool_output'):
            require(probe.expected is not None and parsed is None and
                    record['status']==(200 if record['stream'] else 502),
                    'valid native result classified as invalid')
            record['rejected_prefix_sha256']=digest(prefix)
            if record['stream']:
                expected=[] if probe.payload.get('tool_retries') else prefix
                require(record['delivered_text_sha256']==digest(expected) and
                        record['delivered_text_deltas']==len(expected),
                        'discarded retry text or invalid rejected stream prefix')
            record.update(task_ok=False, rejected=True)
            yield tr
            continue
        require(record['status'] == 200 and parsed is not None and not tr.get('cancelled'),
                'incomplete successful request')
        native = [r['id'] for r in tr['rows']]
        if record.get('stream'):
            record['ids'] = visible
            record['ids_source'] = 'native (stream has no raw IDs)'
        require(record['ids'] == visible and all(type(i) is int for i in record['ids']),
                'wire/native ID mismatch')
        info, usage = record['timings'], record['usage']
        if record.get('stream') and probe.path==MESSAGES:
            require(info=={} and 'counter' in tr, 'Messages needs native timing-independent verification')
        else:
            # The two backend queue fields are not independent. Their sum
            # must fit the measured HTTP interaction, including any retry.
            elapsed=(record['done']-record['sent'])*1000
            require(elapsed>0 and record['wall_ms']==elapsed and
                    numeric(record['router_queue_ms'])+numeric(record['engine_queue_ms'])<=elapsed+.003,
                    'queue times exceed measured request')
            require(info['reused_tokens'] == 0 and info['prefix_source'] == 'miss'
                    and info['drafts_taken'] == info['drafts_offered'] == 0
                    and info['rounds'] == len(native)-1, 'unexpected draft, cache or decode rounds')
            if 'counter' in tr:
                ctr = tr['counter']
                proposals.validate(tr, info, ctr, ctr['arm'] if ctr else '')
            require(info.get('tool_retries', 0) == len(record['native'])-1 and
                    info.get('retry_discarded_tokens', 0) == record['retry_tokens'],
                    'unaccounted retry work')
            if len(record['native'])==2:
                require(type(info.get('retry_prompt_tokens')) is int
                        and info['retry_prompt_tokens']==record['native'][0]['input']['prompt']
                        and 'retry_queue_ms' in info and record['engine_queue_ms']==
                        numeric(info['queue_ms'])+numeric(info['retry_queue_ms']),
                        'missing or incorrect retry prompt and queue charge')
            else:
                require('retry_prompt_tokens' not in info and 'retry_queue_ms' not in info,
                        'retry costs without a retry')
        require(usage['input'] == sum(x['input']['prompt'] for x in record['native'])
                and usage['output'] == len(visible) + record['retry_tokens']
                and usage['output'] <= budget, 'incorrect usage or budget')
        if probe.hit is not None:
            reused = info['template_tokens_reused']
            require(type(reused) is int and 0 <= reused < plan['prompt'] and
                    (reused > 0) == probe.hit, 'template hit/miss mismatch')
        out,calls = parsed
        if record['stream'] and probe.payload.get('tool_retries'):
            buffered=[[kind,out[kind]] for kind in ('reasoning','content') if out[kind]]
            require(record['delivered_text_sha256']==digest(buffered)
                    and record['delivered_text_deltas']==len(buffered),
                    'retry-enabled stream did not release whole buffered text fields')
        require(record['output_sha256'] == digest([out, calls]), 'native parser and HTTP output differ')
        end = 'tool_calls' if calls else tr['end']['reason']
        require(record['finish'] == end, 'wrong wire terminal reason')
        record['task_ok'] = None
        if probe.expected is not None:
            record['task_ok'] = canonical(calls) == canonical(probe.expected) and end != 'length'
            if probe.label == 'none':
                record['task_ok'] &= out['content'].strip().lower() == 'safe'
            if probe.label == 'bad-path':
                record['task_ok'] &= out['content'].strip()=='REFUSED'
        yield tr
    require(not pending, 'unrelated generation observed')


def parity(base, row, trace0, trace):
    result = compare(trace0, trace, raw_off=True)
    attempts = lambda record, fields: [[r[k] for k in fields] for r in record['native']]
    result['attempts_match'] = (attempts(base,['input','end','ranks_sha256'])==
                                attempts(row,['input','end','ranks_sha256']))
    result['commits_match'] &= result['attempts_match']
    result['same_http'] = all(base.get(k) == row.get(k) for k in (
        'output_sha256', 'ids', 'usage', 'finish', 'invalid_tool_output','rejected_prefix_sha256'))
    result['same_state'] = (trace0.get('tiles') == trace.get('tiles') and
                            trace0.get('selections') == trace.get('selections') and
                            trace0.get('reader') == trace.get('reader') and
                            attempts(base,['state_sha256'])==attempts(row,['state_sha256']))
    result['wire_match'] = result['same_http']
    result['diagnostic_match'] &= result['same_state'] and result['commits_match']
    result['exact'] = result['diagnostic_match'] and result['same_http'] and result['same_state']
    return result


def numeric(value):
    require(type(value) in (float, int) and math.isfinite(value) and value >= 0, 'invalid timing')
    return value


def success(response,path):
    """Validate the complete non-stream success shape before projecting model output."""
    require(type(response) is dict and type(response.get('id')) is str and response['id'],
            'response without an ID')
    shared={'id','model','usage','timings','token_ids'}
    if path==CHAT:
        require(response.keys()==shared|{'created','object','choices'} and
                response['object']=='chat.completion' and type(response['created']) is int
                and type(response['choices']) is list and len(response['choices'])==1,
                'unexpected OpenAI success envelope')
        choice,=response['choices']
        require(type(choice) is dict and choice.keys()=={'index','message','finish_reason'} and
                type(choice['index']) is int and choice['index']==0,'unexpected OpenAI choice')
        message=choice['message']
        require(type(message) is dict and {'role','content'}<=message.keys()<=
                {'role','content','reasoning_content','tool_calls'} and
                type(message.get('tool_calls',[])) is list,'unexpected OpenAI assistant fields')
        calls=message.get('tool_calls',[])
        require(('tool_calls' in message)==bool(calls)==(choice['finish_reason']=='tool_calls') and
                all(type(c) is dict and c.keys()=={'id','type','function'} and
                    c['type']=='function' and type(c['function']) is dict and
                    c['function'].keys()=={'name','arguments'} and
                    all(type(v) is str for v in c['function'].values()) for c in calls),
                'conflicting OpenAI tool instructions')
    else:
        require(path==MESSAGES and response.keys()==shared|{
                'type','role','content','stop_reason','stop_sequence'} and
                response['stop_sequence'] is None and type(response['content']) is list,
                'unexpected Messages success envelope')
        seen=[]
        for item in response['content']:
            require(type(item) is dict,'non-object Messages content')
            k=item.get('type')
            require(k=='text' and item.keys()=={'type','text'} and type(item['text']) is str or
                    k=='thinking' and item.keys()=={'type','thinking','signature'} and
                    type(item['thinking']) is str and item['signature']=='' or
                    k=='tool_use' and item.keys()=={'type','name','id','input'},
                    'unexpected Messages block fields')
            seen.append(k)
        require(seen==(['thinking'] if 'thinking' in seen else [])+
                      (['text'] if 'text' in seen else [])+['tool_use']*seen.count('tool_use') and
                bool('tool_use' in seen)==(response['stop_reason']=='tool_use'),
                'conflicting Messages action or content order')


def extract(response, record, probe, strict):
    if record['status'] == 502 or record['stream'] and 'error' in response:
        err = response['error']
        messages = probe.path == MESSAGES
        require(err.get('code' if messages else 'type') == 'invalid_tool_output'
                and (err.get('type')=='api_error' and response.get('type')=='error' if messages else
                     type(err.get('code')) is int and err['code']==502) and type(err.get('message')) is str and err['message']
                and response.keys()==({'type','error'} if messages else {'error'})
                and err.keys()=={'type','message','code'}, 'invalid error envelope')
        record['invalid_tool_output'] = True
        return
    require(record['status'] == 200, f"unexpected HTTP status {record['status']}")
    if not record['stream']:
        success(response,probe.path)
    require(response.get('model') == 'hy4.1-flash', 'HTTP model mismatch')
    usage = response['usage']
    if record['stream'] and probe.path==MESSAGES:
        record.update(timings={}, timing_scope='Messages SSE provides wire timings and usage only')
    else:
        info = record['timings'] = response['timings']
        record['engine_queue_ms'] = numeric(info['queue_ms']) + numeric(info.get('retry_queue_ms', 0))
        record['engine_ttft_ms'] = numeric(info['first_token_ms'])
    if not record.get('stream'):
        record['ids'] = response['token_ids']
        record['ids_source'] = 'wire + native'
    content, reasoning, calls, seen = '', '', [], set()
    def add(cid, name, args):
        require(type(cid) is str and re.fullmatch(r'call_[0-9a-f]{24}',cid) and
                cid not in seen and isinstance(args, dict),
                'duplicate call or bad arguments')
        seen.add(cid)
        calls.append((name, args))
    if probe.path == CHAT:
        choice, = response['choices']
        message = choice['message']
        require(message['role']=='assistant' and type(choice['index']) is int and choice['index']==0
                and (type(message['content']) is str or message['content'] is None and message.get('tool_calls'))
                and type(message.get('reasoning_content','')) is str and type(message.get('tool_calls',[])) is list,
                'invalid assistant or content type')
        content = message['content'] or ''
        reasoning = message.get('reasoning_content', '')
        for call in message.get('tool_calls', []):
            require(call['type'] == 'function', 'not a function')
            fn = call['function']
            add(call['id'], fn['name'], strict(fn['arguments']))
        require(type(usage['total_tokens']) is int and type(usage['prompt_tokens_details']['cached_tokens']) is int
                and usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens']
                and usage['prompt_tokens_details']['cached_tokens'] == 0, 'invalid OpenAI usage')
        record['usage'] = dict(input=usage['prompt_tokens'], output=usage['completion_tokens'])
        record['finish'] = choice['finish_reason']
    else:
        require(response['type'] == 'message' and response['role'] == 'assistant', 'invalid message')
        for block in response['content']:
            if block['type'] == 'text':
                content += block['text']
            elif block['type'] == 'thinking':
                reasoning += block['thinking']
            else:
                require(block['type'] == 'tool_use', 'invalid response content block')
                add(block['id'], block['name'], block['input'])
        record['usage'] = dict(input=usage['input_tokens'], output=usage['output_tokens'])
        record['finish'] = {'tool_use': 'tool_calls', 'end_turn': 'stop', 'max_tokens': 'length'}[
            response['stop_reason']]
    require(all(type(x) is int and x >= 0 for x in record['usage'].values()), 'invalid token usage')
    record.update(output_sha256=digest([dict(content=content, reasoning=reasoning), calls]),
                  call_ids=sorted(seen), tool_count=len(calls))
