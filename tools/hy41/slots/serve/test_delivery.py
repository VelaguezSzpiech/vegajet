#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Cold CPU engine, generated HTTP handler, real small socket buffers and owner EOF."""
from concurrent.futures import ThreadPoolExecutor
import argparse
from http.client import HTTPResponse
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_transport as t
from seal_transport import RUNTIME, SERVE, HOST, need, verified

def wait(test, seconds=4):
    end=time.monotonic()+seconds
    while not test():
        need(time.monotonic()<end,'timed out waiting for fixture state')
        time.sleep(.002)

def one(d, width, scenario):
    e=d['E']=d['PrivateEngine'](width,0)
    ci,co=os.pipe()
    ei,eo=os.pipe()
    r,s=os.pipe()
    verified(t.PROBE,t.DRIVER)
    with tempfile.TemporaryFile(dir=SERVE) as log, \
         subprocess.Popen([t.PROBE,str(width),f'{ci}:{eo}'],pass_fds=(ci,eo),
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.DEVNULL,
            env=dict(HY41_TRACE_COMMITTED='2',HY41_RESET_FAR_PADDING='1')) as child, \
         os.fdopen(co,'wb',0) as writer, os.fdopen(ei,'rb',0) as reader, \
         os.fdopen(s,'wb',0) as control, os.fdopen(r,'rb',0) as rx:
        os.close(ci)
        if scenario!='late':os.close(eo)
        e.attach(child,writer,reader)
        wait(lambda:e.context)
        previous=signal.signal(signal.SIGTERM,e.interrupt)
        left,right=socket.socketpair()
        left.settimeout(8)
        right.setsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF,4096)
        answer={}
        thread=None
        try:
            if scenario=='late':
                def after_exit():
                    wait(lambda:child.poll() is not None)
                    os.kill(os.getpid(),signal.SIGTERM)
                    time.sleep(.03)
                    os.close(eo)
                th=threading.Thread(target=after_exit,daemon=True)
                th.start()
                d['sender'](control,t.FIXTURE_KEY)
                status=e.wait_for_drain(rx.fileno(),t.FIXTURE_KEY)
                th.join(3)
                need(status==75 and child.returncode==0 and e.interrupted and not th.is_alive(),
                     'late interruption returned success')
                return dict(width=width,case=scenario,status=status)
            stream=scenario=='sse'
            if stream:
                payload=dict(messages=[dict(role='user',content='x = 124\n'*700)],
                             reasoning_effort='no_think',max_tokens=512,drafts=False,
                             temperature=0,prefix_cache='off',stream=True,
                             stream_options=dict(include_usage=True))
                path='/v1/chat/completions'
            else:
                payload=t.payload(2049,77,4096)
                path='/v1/completions'
            wire=json.dumps(payload).encode('ascii')
            def server():
                try:
                    d['Handler'](right,('127.0.0.1',1),None)
                finally:
                    right.close()
            thread=threading.Thread(target=server,daemon=True)
            thread.start()
            left.sendall(f'POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: {len(wire)}\r\n\r\n'.encode()+wire)
            wait(lambda:e._next>10**11 and e.inflight()>0 and (stream or not e._jobs and e.last))
            time.sleep(.03)
            need(thread.is_alive() and e.inflight()==1 and e._responses,
                 'did not force outstanding application write')
            if not stream:need(not e._jobs and e.last['completion_tokens']==4096,'native work still active')
            def receive():
                wait(lambda:e._closing)
                need(not e._eof_sent and not e.begin_response() and child.poll() is None,
                     'new handler admitted or child stopped under backpressure')
                time.sleep(.05)
                if scenario=='blocked':
                    wait(lambda:child.poll() is not None,7)
                resp=HTTPResponse(left)
                resp.begin()
                data=resp.read()
                need(resp.status==200 and len(data)>8192,'short or unsuccessful response')
                if stream:
                    frames=[l[6:] for l in data.splitlines() if l.startswith(b'data: ')]
                    need(frames[-1]==b'[DONE]' and frames.count(b'[DONE]')==1 and
                         json.loads(frames[-2])['usage']['completion_tokens']==512,'missing terminal SSE')
                else:
                    need(int(resp.getheader('Content-Length'))==len(data) and
                         json.loads(data)['token_ids']==t.expected(payload),'incomplete raw reply')
                thread.join(2)
                need(not thread.is_alive() and not e._responses,'lost handler')
                return len(data)
            with ThreadPoolExecutor(1) as pool:
                receipt=pool.submit(receive)
                d['sender'](control,t.FIXTURE_KEY)
                try:
                    status=e.wait_for_drain(rx.fileno(),t.FIXTURE_KEY)
                except RuntimeError as err:
                    need(scenario=='blocked' and 'drain timeout' in str(err),'unexpected control error')
                    status=71
                answer['delivered_bytes']=receipt.result(timeout=9)
                need(status==(71 if scenario=='blocked' else 0),'wrong shutdown status')
                log.seek(0)
                drains=log.read().count(b'HY41SLOT DRAIN ')
                need(drains==int(status==0) and bool(e._eof_sent)==(status==0),'false lifecycle claim')
                return dict(width=width,case=scenario,status=status,drains=drains,**answer)
        finally:
            left.close()
            right.close()
            if child.poll() is None:
                child.kill()
                child.wait(timeout=2)
            signal.signal(signal.SIGTERM,previous)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('archive')
    a=parser.parse_args()
    need(re.fullmatch('sealed-tag-[ab][0-9]+',a.archive) and not os.getenv('GPUQ_JOB_ID')
         and not os.getenv('GPUQ_CARDS') and not os.getenv('HY41_HEAT'),'ordinary CPU only')
    home=SERVE/a.archive
    source=(home/RUNTIME/'hy41_serve.py').read_text()
    need((home/RUNTIME/'independent.py').read_bytes()==Path(t.independent.__file__).read_bytes()
         and source==t.make.changes(t.BASE,HOST)[str(RUNTIME/'hy41_serve.py')]
         and 'signal.signal(s, E.interrupt)' in source,'unsealed test source')
    for w in (2,4):
        d=t.api(w,source,home)
        for scenario in ('json','sse','late','blocked'):
            print(json.dumps(one(d,w,scenario)),flush=True)

if __name__=='__main__':main()
