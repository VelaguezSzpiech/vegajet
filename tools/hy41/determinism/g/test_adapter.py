#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU calls to the staged Python handler with its engine and transport replaced."""
from contextlib import redirect_stdout,redirect_stderr
from io import StringIO
from pathlib import Path
import os
import socket
import subprocess
import sys
from unittest.mock import patch

from turns import prepare
from compare import require


def api(build,flags):
    p=build/'hy41_serve.py'
    source=p.read_text()
    require(source.count('\nS = Server(')==1,'adapter shape changed')
    source=source.split('\nS = Server(')[0]
    env={'__file__':str(p),'__name__':'fixture'}
    with patch.object(sys,'argv',[str(p),'--ctx','262144','--stock',*flags]):
        exec(compile(source,str(p),'exec'),env)
    return env


def run(handler,env,q,expected,broken=False):
    replies=[]
    h=object.__new__(handler)
    h.reply=lambda code,response,**kwargs:replies.append((code,response))
    engine=env['E']
    engine.context=262144
    def ask(ids,budget,drafts,policy,check_client,timing):
        require(tuple(ids)==expected.ids and budget==8 and drafts==expected.q['drafts'],'wrong request')
        if expected.mode=='off':
            require(policy==' off','off directive changed')
        else:
            require(policy.startswith(' multi:') and int(policy.split(':')[-2])==expected.shared,
                    'wrong multiprefix policy')
        yield ['START','x',str(expected.expect+1 if broken else expected.expect),'42',
               'session-ram' if expected.expect else 'miss']
        yield ['TOK','x',*(['219']*8)]
        yield ['END','x','length','7','0','0','42.0']
    engine.ask=ask
    local,peer=socket.socketpair()
    with local,peer,redirect_stdout(StringIO()):
        h.connection=local
        h.answer(q,True)
    require(len(replies)==1,'missing or duplicate response')
    status,response=replies[0]
    if broken:
        require(status==502,'invalid hit accepted')
        return
    require(status==200 and response['token_ids']==[219]*8,'token IDs changed')
    require(response['usage']['prompt_tokens_details']['cached_tokens']==expected.expect,
            'usage changed')


def main():
    project=Path(sys.argv[1]).resolve()
    build=Path(sys.argv[2]).resolve()
    seq=prepare(project,build,'all')
    off=api(build,[])
    require(not off['a'].session_mib,'default activation')
    q=seq[9]
    try:
        run(off['Handler'],off,q.q,q)
    except off['Bad']:
        pass
    else:
        raise ValueError('multi accepted without activation')
    flags=['--session-mib','768','--session-slots','8']
    with patch.dict(os.environ,HY41_RESET_FAR_PADDING='0'),redirect_stderr(StringIO()):
        try:
            api(build,flags)
        except SystemExit as exc:
            require(exc.code==2,'wrong refusal')
        else:
            raise ValueError('missing tail correction accepted')
    with patch.dict(os.environ,HY41_RESET_FAR_PADDING='1'):
        env=api(build,flags)
        # Intercept the exact host argv before any child or native code starts.
        pipes=[]
        def pipe():
            a,b=os_pipe()
            pipes.extend((a,b))
            return a,b
        os_pipe=os.pipe
        def refuse(cmd,**kwargs):
            require(cmd[-4:-1]==['--g-ram','8','768'] and len(cmd[-1])==64,'wrong host config')
            require(kwargs['env']['HY41_RESET_FAR_PADDING']=='1','missing reset')
            raise InterruptedError
        with patch.object(subprocess,'Popen',side_effect=refuse),patch.object(os,'pipe',side_effect=pipe):
            try:
                env['E'].start()
            except InterruptedError:
                pass
            finally:
                for fd in pipes:
                    os.close(fd)
    for turn in seq:
        run(env['Handler'],env,turn.q,turn)
    run(env['Handler'],env,q.q,q,True)
    for change in ({'cache_session':''},{'cache_group':q.q['cache_session']},
                   {'cache_anchor':True},{'cache_anchor':len(q.ids)},{'cache_group':'bad'}):
        try:
            run(env['Handler'],env,dict(q.q,**change),q)
        except (ValueError,env['Bad']):
            pass
        else:
            raise ValueError('invalid session metadata accepted')
    print('PASS 27 staged handler turns, host argv, default-off, stale/invalid config and bad hit tests')


if __name__=='__main__':
    main()
