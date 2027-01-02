# SPDX-License-Identifier: AGPL-3.0-only
"""Validate the full held-out response before frozen normalization or rejection classification."""
import re
import math
import sys
import time
from types import SimpleNamespace

from common import bind, localhost, require, strict_json
from evidence import success
from workload import CHAT

RAW='/v1/completions'


def policy(tm):
    """Validate metadata before any lossy projection into the retained observations."""
    require(type(tm) is dict and tm.get('prefix_source')=='miss'
            and type(tm.get('reused_tokens')) is int and tm['reused_tokens']==0
            and not {'template_tokens_reused','tool_retries','retry_discarded_tokens',
                     'retry_prompt_tokens','retry_queue_ms','wall_ms','discarded'}.intersection(tm),
            'cached or retried held-out response')
    require(all(type(tm.get(k)) is int and tm[k]>=0 for k in ('rounds','drafts_offered','drafts_taken'))
            and tm['drafts_taken']<=tm['drafts_offered'] and 'queue_ms' in tm,
            'missing or malformed held-out counters')
    for k in ('queue_ms','prompt_ms','decode_ms','first_token_ms','render_ms','tokenize_ms'):
        if k in tm:
            require(type(tm[k]) in (int,float) and math.isfinite(tm[k]) and tm[k]>=0,
                    'invalid held-out timing')
    if 'rendered_prompt_bytes' in tm:
        require(type(tm['rendered_prompt_bytes']) is int and tm['rendered_prompt_bytes']>0,
                'invalid held-out prompt size')


def rates(tm,usage,chat):
    """Reconstruct the auxiliary rates before retaining only their source measurements."""
    prompt=tm['prompt_ms']
    decode_ms=tm['decode_ms']
    count=usage['completion_tokens']
    expected={}
    if decode_ms and count>1:
        expected['tokens_per_second']=round(1000*(count-1)/decode_ms,1)
    if prompt:
        expected['prompt_tokens_per_second']=round(1000*usage['prompt_tokens']/prompt,1)
    if chat:
        expected.update(prefill_ms=prompt,prompt_tok_per_s=expected.get('prompt_tokens_per_second',0),
                        decode_tok_per_s=expected.get('tokens_per_second',0))
    for k in ('tokens_per_second','prompt_tokens_per_second','prefill_ms','prompt_tok_per_s','decode_tok_per_s'):
        require((k in tm)==(k in expected) and (k not in tm or
                type(tm[k]) is type(expected[k]) and tm[k]==expected[k]),
                'contradictory held-out rate')


def bound(reply,body,count,text):
    tm=reply['timings']
    if reply['usage']['prompt_tokens']!=count or ('messages' in body and
       (tm.get('reasoning_history')!=body.get('reasoning_history') or
        tm.get('rendered_prompt_bytes')!=len(text.encode()))):
        raise RuntimeError('invalid held-out transport envelope')


def decode(raw,path,status=200):
    try:
        obj=strict_json(raw)
        require(type(obj) is dict and path in (RAW,CHAT),'foreign transport endpoint')
        if 'error' in obj:
            err=obj['error']
            require(status==502 and obj.keys()=={'error'} and type(err) is dict and err.keys()=={'type','message','code'}
                    and type(err['code']) is int and err['code']==502 and
                    err['type']=='invalid_tool_output' and type(err['message']) is str and err['message'],
                    'conflicting held-out rejection')
            return obj
        prefix='chatcmpl-' if path==CHAT else 'cmpl-'
        require(status==200 and type(obj['id']) is str and re.fullmatch(prefix+r'[0-9a-f]{32}',obj['id'])
                and type(obj['created']) is int and obj['created']>0,'wrong held-out response ID')
        policy(obj['timings'])
        if path==CHAT:
            success(obj,CHAT)
            message=obj['choices'][0]['message']
            require(all(re.fullmatch(r'call_[0-9a-f]{24}',t['id']) for t in message.get('tool_calls',[])),
                    'off-profile held-out tool ID')
            require(all(type(strict_json(t['function']['arguments'])) is dict
                        for t in message.get('tool_calls',[])), 'invalid held-out argument JSON')
        else:
            require(obj.keys()=={'model','object','created','id','choices','token_ids','timings','usage'}
                    and obj['object']=='text_completion' and type(obj['created']) is int
                    and type(obj['id']) is str and obj['id'] and type(obj['choices']) is list
                    and len(obj['choices'])==1,'conflicting raw success')
            choice,=obj['choices']
            require(type(choice) is dict and choice.keys()=={'index','text','finish_reason'}
                    and type(choice['index']) is int and choice['index']==0 and type(choice['text']) is str
                    and choice['finish_reason'] in ('stop','length'),'conflicting raw action')
        usage=obj['usage']
        ids=obj['token_ids']
        require(type(ids) is list and all(type(token) is int and token>=0 for token in ids),
                'invalid token array')
        require(obj['model']==localhost.MODEL and type(usage) is dict and
                all(type(usage[k]) is int and usage[k]>=0 for k in
                    ('prompt_tokens','completion_tokens','total_tokens')) and
                usage['prompt_tokens']>0 and usage['completion_tokens']==len(ids)
                and usage['total_tokens']==usage['prompt_tokens']+len(ids) and
                type(usage['prompt_tokens_details']['cached_tokens']) is int and
                usage['prompt_tokens_details']['cached_tokens']==0,'invalid held-out usage')
        rates(obj['timings'],usage,path==CHAT)
        if not ids:
            choice=obj['choices'][0]
            empty=(choice['message']=={'role':'assistant','content':''} if path==CHAT else
                   choice['text']=='')
            require(empty and choice['finish_reason']=='stop' and all(obj['timings'][k]==0 for k in
                    ('drafts_taken','drafts_offered','rounds')),'contradictory empty answer')
        return obj
    except (ValueError,TypeError,KeyError,AttributeError,RecursionError,OverflowError) as error:
        # Never charge a malformed envelope to the model as a wrong answer.
        raise RuntimeError('invalid held-out transport envelope') from error


def exchange(port,path,deadline,body,*,dispatch=None):
    # Bind this request only. The original socket, countdown and alarm remain
    # owned by the frozen transport, including its finally block.
    status=None
    outer=sys.exception()
    failure=None

    def lineage(exc):
        names=[]
        seen=set()
        while exc is not None and exc is not outer:
            if id(exc) in seen:
                names.append('cyclic')
                break
            seen.add(id(exc))
            names.append(type(exc).__name__)
            exc=exc.__context__ or exc.__cause__
        return names

    def remember(exc,phase):
        nonlocal failure
        if failure is not None or exc is None or exc is outer:
            return
        failure=dict(observed_ns=time.monotonic_ns(),deadline_ns=round(deadline*1e9),
                     phase=phase,names=lineage(exc))

    def observe(phase,operation,*args,**kwargs):
        try:
            return operation(*args,**kwargs)
        except BaseException as error:
            remember(error,phase)
            raise

    class CheckedResponse:
        def __init__(self,response):
            self.raw=response
            self.status=response.status
            self.length=response.length

        def __enter__(self):
            self.response=observe('enter',self.raw.__enter__)
            return self

        def read(self):
            return observe('read',self.response.read)

        def __exit__(self,kind,error,backtrace):
            remember(error,'response')
            suppress=observe('exit',self.raw.__exit__,kind,error,backtrace)
            if suppress and error is not None:
                raise RuntimeError('response handler suppressed an exchange failure')
            return suppress

    base=localhost.http.client
    class Checked(base.HTTPConnection):
        def close(self):
            # The frozen finally clause checks its deadline after closing the
            # socket. Preserve an in-flight error before that check can mask it.
            remember(sys.exception(),'pending')
            return observe('close',super().close)

        def connect(self):
            return observe('connect',super().connect)

        def request(self,*args,**kwargs):
            # A cold task may reach the transport after the initial render
            # but before sending anything. Keep the same absolute deadline.
            localhost.remaining(deadline)
            if dispatch is not None:
                dispatch()
            return observe('request',super().request,*args,**kwargs)

        def getresponse(self):
            nonlocal status
            response=observe('getresponse',super().getresponse)
            status=response.status
            media=response.headers.get_all('Content-Type',[])
            lengths=response.headers.get_all('Content-Length',[])
            if not (len(media)==1 and media[0].strip().lower() in
                    ('application/json','application/json; charset=utf-8')
                    and not any(k in response.headers for k in
                        ('Transfer-Encoding','Content-Encoding','X-VJ-Template-Key'))
                    and len(lengths)==1
                    and type(response.length) is int and 0<response.length<=8<<20
                    and lengths[0].strip()==str(response.length)):
                response.close()
                raise RuntimeError('invalid held-out transport envelope')
            return CheckedResponse(response)
    http=SimpleNamespace(client=SimpleNamespace(HTTPConnection=Checked,HTTPException=base.HTTPException))
    request=bind(localhost.exchange,http=http,strict_json=lambda raw:decode(raw,path,status))
    try:
        return request(port,path,deadline,body)
    except TimeoutError as error:
        # A transport operation that timed out is not itself proof that the
        # model used its budget. A clean final check inside exchange still
        # lacks normalization, and measurements.deadline_class excludes it.
        remember(error,'deadline')
        if (failure['phase']!='deadline' or failure['observed_ns']<failure['deadline_ns'] or
                set(failure['names']+lineage(error))!={'TimeoutError'}):
            transport=OSError('ambiguous exchange timeout')
            transport.deadline_collision=failure
            raise transport from error
        raise


def complete(session,request,ids,deadline):
    def observed(port,path,expiry,body):
        return exchange(port,path,expiry,body,dispatch=session.dispatch)
    checked=bind(localhost.Session.complete,exchange=observed)
    return checked(session,request,ids,deadline)
