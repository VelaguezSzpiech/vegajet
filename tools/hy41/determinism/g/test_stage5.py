#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the staged HTTP handler and normalizer in memory with synthetic commits."""
from contextlib import redirect_stdout
from email.message import Message
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import secrets
import socket
import sys
from unittest.mock import patch

from stage5 import PROTOCOL, verify
from test_adapter import api
from compare import require


def encode(value):
    return json.dumps(value,ensure_ascii=False).encode()


def tool(path):
    return ('<tool_call:opensource>read<arg_key:opensource>path</arg_key:opensource>'
            f'<arg_value:opensource>{path}</arg_value:opensource></tool_call:opensource>')


def post(env,url,data,answer,hit=512):
    h=object.__new__(env['Handler'])
    h.path=url
    h.headers=Message()
    payload=encode(data)
    h.rfile=BytesIO(payload)
    h.headers['Content-Length']=str(len(payload))
    h.wfile=BytesIO()
    status=[]
    replies=[]
    h.send_response=lambda n:status.append(n)
    h.send_header=lambda *args:None
    h.end_headers=lambda:None
    def reply(n,body,**kw):
        status.append(n)
        replies.append(body)
    h.reply=reply
    eng=env['E']
    eng.context=262144
    seen=[]
    def ask(ids,budget,drafts,policy,check_client,timing):
        require(len(ids)>512 and budget==512 and not drafts,'invalid native request')
        require(policy==' multi:'+data['cache_session']+':-:0:0','wrong private capability')
        seen.append(tuple(ids))
        tokens=env['T'].encode(answer)
        yield ['START','x',str(hit),'3','session-ram' if hit else 'miss']
        yield ['TOK','x',*[str(t) for t in tokens]]
        yield ['END','x','stop',str(len(tokens)-1),'0','0','1.0']
    eng.ask=ask
    local,peer=socket.socketpair()
    with local,peer,redirect_stdout(StringIO()):
        h.connection=local
        h.do_POST()
    require(len(status)==1 and len(seen)<=1,'duplicate answer or native request')
    return status[0],(replies[0] if replies else h.wfile.getvalue()),seen


def main(build):
    entries=verify(build)
    require(not (PROTOCOL&entries.keys()) or PROTOCOL<=entries.keys(),'partial bridge')
    with patch.dict(os.environ,HY41_RESET_FAR_PADDING='1'):
        env=api(build,['--session-mib','768','--session-slots','8'])
    schema=dict(type='object',properties=dict(path=dict(type='string')),required=['path'],
                additionalProperties=False)
    base=dict(model='hy4.1-flash',max_tokens=512,
              messages=[dict(role='user',content='Read this path. '*180)],
              return_token_ids=True,drafts=False,prefix_cache='multi',cache_session=secrets.token_hex(32))
    oa=dict(**base,reasoning_effort='no_think',tool_choice='required',
            tools=[dict(type='function',function=dict(name='read',parameters=schema))])
    an=dict(**base,thinking=dict(type='disabled'),tool_choice=dict(type='any'),
            tools=[dict(name='read',input_schema=schema)])
    paths=['héllo🙂','0012']
    text='<tool_calls:opensource>'+''.join(map(tool,paths))+'</tool_calls:opensource>'
    chat='/v1/chat/completions'
    msgs='/v1/messages'
    status,opening,ids=post(env,chat,oa,text,0)
    require(status==200 and ids and opening['timings']['prefix_source']=='miss','OpenAI miss')
    canonical=[dict(path=x) for x in paths]
    calls=opening['choices'][0]['message']['tool_calls']
    require([json.loads(c['function']['arguments']) for c in calls]==canonical and
            len({c['id'] for c in calls})==2,'OpenAI tool conversion')
    status,cached,seen=post(env,chat,oa,text)
    require(status==200 and seen==ids and opening['token_ids']==cached['token_ids'] and
            cached['usage']['prompt_tokens_details']['cached_tokens']==512,'OpenAI hit')
    for change in ({'cache_session':''},{'cache_group':oa['cache_session']},
                   {'cache_anchor':True},{'cache_anchor':len(ids[0])},{'cache_group':'bad'}):
        status,_,seen=post(env,chat,dict(oa,**change),text)
        require(status==400 and not seen,'malformed session reached engine')
    status,resp,seen=post(env,msgs,an,text)
    if not PROTOCOL<=entries.keys():
        require(status==503 and not seen,'missing adapter did not refuse')
        print('PASS CPU G OpenAI control + explicit Messages refusal, no protocol bridge installed')
        return
    require(status==200 and seen==ids and resp['stop_reason']=='tool_use' and
            resp['token_ids']==opening['token_ids'] and resp['timings']['reused_tokens']==512,
            'Messages hit, IDs or finish')
    require([c['input'] for c in resp['content']]==canonical and
            len({c['id'] for c in resp['content']})==2,'Messages tool conversion')
    status,wire,seen=post(env,msgs,dict(an,stream=True),text)
    frames=[json.loads(line[6:]) for line in wire.splitlines() if line.startswith(b'data: ')]
    require(status==200 and seen==ids and frames[-1]['type']=='message_stop' and
            frames[-2]['delta']['stop_reason']=='tool_use' and
            [json.loads(e['delta']['partial_json']) for e in frames if e['type']=='content_block_delta']
            ==canonical,'tool SSE corruption')
    status,resp,seen=post(env,msgs,an,text[:-3])
    require(status==502 and seen==ids and resp['error']['code']=='invalid_tool_output' and
            'content' not in resp,'malformed tool escaped')
    status,resp,seen=post(env,msgs,an,text,513)
    require(status==502 and seen==ids and resp['error']['code']=='engine_error','unaligned hit')
    print('PASS CPU staged G private messages, OpenAI input/commit identity, two tools, SSE, rejection tests')


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
