# SPDX-License-Identifier: AGPL-3.0-only
"""Read the sealed HY41 event formats. A single completed cluster is the unit of delivery."""
import hashlib
import time
from workload import CHAT, MESSAGES, MODEL, digest
from compare import require

MAX_BODY = 8 << 20


def body(response, strict, limit=MAX_BODY,record=None):
    """The supervised non-stream endpoints send one explicit length and no chunking."""
    media=response.headers.get_all('Content-Type',[])
    valid=len(media)==1 and media[0].strip().lower() in ('application/json','application/json; charset=utf-8')
    if record is not None:
        record.update(media_fields=len(media),media_type='json' if valid else 'invalid')
    require(valid,'invalid JSON media type')
    lengths = response.headers.get_all('Content-Length', [])
    require(len(lengths) == 1 and 'Transfer-Encoding' not in response.headers
            and lengths[0].isascii() and lengths[0].isdecimal()
            and 0 < int(lengths[0]) <= limit, 'invalid response framing')
    data = response.read(limit+1)
    require(len(data) == int(lengths[0]), 'truncated response body')
    return strict(data)


def frames(response, deadline, strict, record):
    size = events = 0
    sha = hashlib.sha256()
    record.update(sse_sha256=sha.hexdigest(),sse_bytes=0,sse_events=0)
    kind = payload = None
    while True:
        require(time.monotonic() < deadline, 'stream deadline')
        line = response.readline(MAX_BODY + 1)
        if not line:
            require(kind is payload is None and events > 0, 'missing event delimiter')
            break
        sha.update(line)
        size += len(line)
        record.update(sse_sha256=sha.hexdigest(),sse_bytes=size)
        require(size <= MAX_BODY and line.endswith(b'\n'), 'short or oversize event stream')
        line = line.removesuffix(b'\n').removesuffix(b'\r')
        if line.startswith(b':'):
            require(kind is payload is None, 'interleaved keepalive')
            continue
        if not line:
            if payload is None:
                require(kind is None, 'empty named event')
                continue
            events += 1
            require(events <= 16384, 'too many events')
            record['sse_events']=events
            yield kind, payload
            kind = payload = None
        elif line.startswith(b'event: '):
            require(kind is payload is None, 'extra SSE field')
            kind = line[7:].decode('ascii')
        else:
            require(line.startswith(b'data: ') and payload is None, 'invalid event boundary')
            payload = line[6:] if line[6:]==b'[DONE]' else strict(line[6:])
            require(isinstance(payload,dict) or payload == b'[DONE]', 'invalid data event')


def chat(events, record, delivered):
    ident = terminal = None
    text = {'content':'','reasoning_content':''}
    done = False
    for name,item in events:
        require(name is None and not done, 'unexpected OpenAI SSE event')
        if item == b'[DONE]':
            require(terminal is not None, 'early stream end')
            done = True
            continue
        require(terminal is None, 'event after terminal frame')
        if 'error' in item:
            require(ident and item.keys()=={'error'}, 'mixed stream error')
            terminal = item
            continue
        require(item.keys()<={'id','created','model','object','choices','usage','timings'}
                and item['model'] == MODEL and item['object']=='chat.completion.chunk'
                and type(item['id']) is str and item['id'], 'wrong stream identity')
        choice, = item['choices']
        delta = choice['delta']
        reason = choice['finish_reason']
        require(choice.keys()=={'index','delta','finish_reason'}
                and type(choice['index']) is int and choice['index']==0 and type(delta) is dict
                and (reason is not None or not {'timings','usage'}.intersection(item)),
                'wrong stream index')
        if ident is None:
            require(delta=={'role':'assistant','content':''} and reason is None, 'invalid first role')
            record['stream_id'] = ident = item['id']
            continue
        require(ident==item['id'], 'stream identity changed')
        if reason is None:
            require(len(delta)==1 and delta.keys() <= text.keys(), 'early call, role or unsupported field')
            field, = delta
            piece = delta[field]
            require(type(piece) is str and piece, 'empty or invalid text delta')
            text[field] += piece
            if delivered(field,piece):
                return None
            continue
        require(reason in ('stop','length','tool_calls') and
                (delta.keys()=={'tool_calls'} if reason=='tool_calls' else not delta),
                'invalid terminal cluster')
        calls = delta.get('tool_calls',[])
        require(type(calls) is list and bool(calls)==(reason=='tool_calls'), 'empty tool group')
        for index, call in enumerate(calls):
            require(type(call.get('index')) is int and call['index']==index and
                    call.keys()=={'index','type','id','function'} and
                    call['function'].keys()=={'name','arguments'}, 'invalid tool metadata or ordering')
        if calls:
            require(not record['cancelled'], 'call during cancellation probe')
            delivered('tool_calls', None)
        choice['message'] = dict(role='assistant', **text, tool_calls=calls)
        terminal = item
    require(done and terminal is not None, 'unterminated OpenAI stream')
    return terminal


def messages(events, strict, record, delivered):
    msg = block = None
    ping = complete = stopped = tools = False
    for kind, item in events:
        require(not stopped and type(item) is dict and kind and item['type']==kind, 'invalid Messages event')
        if msg is None:
            require(kind=='message_start' and item.keys()=={'type','message'}, 'missing message start')
            msg = item['message']
            require(msg.keys()=={'id','type','role','model','content','stop_reason','stop_sequence','usage'}
                    and msg['usage']==dict(input_tokens=0,output_tokens=0)
                    and all(type(v) is int for v in msg['usage'].values())
                    and type(msg['id']) is str and msg['id'] and msg['model']==MODEL
                    and msg['role']=='assistant' and msg['type']=='message' and msg['content']==[]
                    and msg['stop_reason'] is msg['stop_sequence'] is None, 'wrong message identity')
            record['stream_id'] = msg['id']
            continue
        if not ping:
            require(kind=='ping' and item.keys()=={'type'},'missing initial ping')
            ping = True
            continue
        if kind=='error':
            require(not tools and not complete and item.keys()=={'type','error'},
                    'published an incomplete or rejected cluster')
            msg, stopped = item, True
            continue
        if kind=='message_stop':
            require(complete and item.keys()=={'type'}, 'missing count or stop reason')
            stopped = True
            continue
        require(not complete, 'event after message delta')
        if kind=='message_delta':
            delta = item['delta']
            require(item.keys()=={'type','delta','usage'} and delta.keys()=={'stop_sequence','stop_reason'}
                    and item['usage'].keys()=={'input_tokens','output_tokens'}
                    and block is None and delta['stop_sequence'] is None and
                    delta['stop_reason'] in ('max_tokens','end_turn','tool_use') and
                    (delta['stop_reason']=='tool_use')==tools, 'invalid stop reason')
            msg.update(delta, usage=item['usage'])
            complete = True
            continue
        require(type(item['index']) is int and item['index']==len(msg['content']), 'nonsequential content')
        if kind=='content_block_start':
            require(block is None and item.keys()=={'type','index','content_block'}, 'overlapping content')
            block = item['content_block']
            mode = block['type']
            if mode=='tool_use':
                require(block.keys()=={'type','name','id','input'} and block['input']=={},
                        'malformed initial tool metadata')
                tools = True
                delivered('tool_use',None)
            else:
                require(not tools and mode in ('thinking','text') and
                        block=={'type':mode,mode:''}, 'unexpected Messages content')
            count = 0
            continue
        require(block is not None, 'unscoped content delta')
        if kind=='content_block_stop':
            require(count and item.keys()=={'type','index'}, 'empty or invalid block')
            msg['content'].append(block)
            block = None
            continue
        require(kind=='content_block_delta' and item.keys()=={'type','index','delta'},'unknown block event')
        delta = item['delta']
        if mode=='tool_use':
            require(not count and delta.keys()=={'type','partial_json'} and
                    delta['type']=='input_json_delta' and type(delta['partial_json']) is str,
                    'invalid or repeated argument delta')
            block['input'] = strict(delta['partial_json'])
            require(type(block['input']) is dict, 'non-object tool arguments')
        else:
            require(delta.keys()=={'type',mode} and delta['type']==mode+'_delta' and
                    type(delta[mode]) is str and delta[mode], 'invalid text delta')
            block[mode] += delta[mode]
            delivered(mode,delta[mode])
        count += 1
    require(stopped, 'missing message stop or error')
    return msg


def read_stream(response, start, deadline, strict, record):
    spans = []
    prefix = []
    def delivered(field,piece):
        spans.append((time.monotonic()-start)*1000)
        if piece is not None:
            prefix.append(['reasoning' if field in ('reasoning_content','thinking') else 'content',piece])
        if record['cancelled']:
            require(record['path']==CHAT and piece and len(spans)==1, 'unexpected cancellation')
            record['first_delta_sha256'] = digest([field,piece])
            return True
        return False
    events = frames(response,deadline,strict,record)
    try:
        if record['path']==CHAT:
            result = chat(events,record,delivered)
        else:
            require(record['path']==MESSAGES and not record['cancelled'], 'unsupported stream path')
            result = messages(events,strict,record,delivered)
        require(record['cancelled']==(result is None), 'disconnect lacked a generated delta')
    finally:
        record['delta_ms'] = spans
        record['delivered_text_sha256'] = digest(prefix)
        record['delivered_text_deltas'] = len(prefix)
        if spans:
            record['wire_ttft_ms'] = spans[0]
    return result
