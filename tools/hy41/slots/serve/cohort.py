# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded private completion fan-out. Persist even a failed individual exchange."""
from concurrent.futures import ThreadPoolExecutor
import base64
from bisect import bisect_right
import hashlib
import http.client
import json
import math
import re
import socket
import threading
import time
from canary import write
from compare import require
from drain import strict_json
from transcript import same
import slot_policy
import bind_http as checks

NS=10**9
LIMIT=8<<20

def limit(start,seconds):
    require(type(start) is type(seconds) is int and start>0 and 340<=seconds<=900,
            'invalid observer budget')
    return start+(seconds-40)*NS

def budget(batch):
    return (sum(len(q.prompt) for q in batch)*NS+109)//110+12*NS

def permit(frame,when,until,cost):
    checks.admitted(frame,when)
    require(when+cost<until,'would consume shutdown reserve')

def delivery(raw):
    return dict(status=200,version=11,content_type='application/json',length=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(),raw=raw.decode('utf-8'))

def response(r,journal=None):
    observed={} if journal is None else journal
    observed.update(status=r.status,version=r.version,declared=r.headers.get_all('Content-Length',[]),
                    media=r.headers.get_all('Content-Type',[]),transfer=r.headers.get_all('Transfer-Encoding',[]),
                    encoding=r.headers.get_all('Content-Encoding',[]),bytes=0,complete=False,
                    sha256=hashlib.sha256(b'').hexdigest(),phase='headers')
    require(r.status==200 and r.version==11 and not r.headers.defects and
            r.headers.get_all('Content-Type',[])==['application/json'] and
            'Content-Encoding' not in r.headers and 'Transfer-Encoding' not in r.headers,
            'invalid HTTP status, encoding or media type')
    values=r.headers.get_all('Content-Length',[])
    require(len(values)==1 and values[0].isascii() and values[0].isdecimal()
            and 0<int(values[0])<=LIMIT and str(int(values[0]))==values[0],
            'invalid HTTP length')
    chunks=bytearray()
    observed['phase']='body'
    try:
        while len(chunks)<int(values[0]):
            part=r.read1(min(65536,int(values[0])-len(chunks)))
            if not part:break
            chunks.extend(part)
    finally:
        observed.update(bytes=len(chunks),sha256=hashlib.sha256(chunks).hexdigest(),
                        received_b64=base64.b64encode(chunks).decode('ascii'),
                        complete=len(chunks)==int(values[0]))
    require(observed['complete'],'short private reply')
    observed['phase']='decode'
    return delivery(bytes(chunks))

def request_wire(raw):
    """Describe the exact bytes handed to HTTPConnection, not a remote receipt."""
    return dict(method='POST',path='/v1/completions',length=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(),
                headers={'Content-Type':'application/json','Connection':'close'})


def outbound(item):
    """Validate the request independently of JSON key sorting in the journals."""
    req=item['request']
    keys=('prompt','drafts','max_tokens','prefix_cache','return_token_ids')
    require(type(req) is dict and set(req)==set(keys),'wrong private POST contract')
    data=json.dumps({k:req[k] for k in keys},allow_nan=False).encode()
    sent=item['outbound']
    require(type(sent) is dict and 0<len(data)<=64<<20,'missing private request bytes')
    invoke,returned,headers=[sent.get(k) for k in ('call_ns','return_ns','headers_ns')]
    require(all(type(v) is int for v in (invoke,returned,headers)) and
            item['start_ns']<=invoke<=returned<=headers<=item['end_ns'] and invoke<headers and
            same(sent,dict(request_wire(data),call_ns=invoke,return_ns=returned,headers_ns=headers)),
            'changed request bytes or HTTP send window')
    return invoke,headers


def handler_windows(rows,proof):
    """Narrow the handler clock check to POST invocation through response headers."""
    scoped={}
    for key,item in rows.items():
        begin,end=outbound(item)
        record=proof['requests'][str(key)]
        # HTTPConnection.request can return after native ACCEPT if the
        # sender is descheduled. Only the invocation and response headers
        # bound the non-streaming native transaction.
        require(begin<=record['accepted_ns']<record['end_ns']<=end,
                'native transaction outside HTTP submission or reply headers')
        scoped[key]=dict(item,start_ns=begin,end_ns=end)
    return scoped


def verify(item,frame,until,cost):
    require(set(item)=={'case','request','body','start_ns','end_ns','wire','outbound'},
            'partial private reply')
    a,b=item['start_ns'],item['end_ns']
    permit(frame,a,until,cost)
    require(checks.ordered_span(a,b) and b<until,'reply inside shutdown reserve')
    invoke,_=outbound(item)
    permit(frame,invoke,until,cost)
    wire=item['wire']
    raw=wire['raw'].encode('utf-8')
    require(0<len(raw)<=LIMIT and same(wire,delivery(raw)) and
            same(strict_json(raw),item['body']),'different private reply bytes')

def stop_socket(sock):
    try:sock.shutdown(socket.SHUT_RDWR)
    except OSError:pass

def status(c,path):
    """Fetch one typed local status reply with a total timeout and retained frame."""
    require(path in ('/health','/v1/models') and c.server.poll() is None,
            'no collector status reader')
    start=time.monotonic_ns()
    until=min(limit(c.started_ns,c.a.seconds),start+5*NS)
    require(start+NS<=until,'insufficient status time')
    item=dict(path=path,start_ns=start)
    c.report.setdefault('status_reads',[]).append(item)
    conn=http.client.HTTPConnection('127.0.0.1',c.port,timeout=.5)
    observed={}
    watchdog=None
    try:
        conn.connect()
        remaining=(until-time.monotonic_ns())/NS
        require(remaining>0,'expired GET')
        conn.sock.settimeout(remaining)
        watchdog=threading.Timer(remaining,stop_socket,args=(conn.sock,))
        watchdog.start()
        conn.request('GET',path,headers={'Connection':'close'})
        with conn.getresponse() as r:
            item['wire']=response(r,observed)
        item['end_ns']=time.monotonic_ns()
        require(item['end_ns']<until,'GET past deadline')
        return strict_json(item['wire']['raw'].encode())
    except BaseException as e:
        item.update(error=repr(e),failed_ns=time.monotonic_ns(),observation=observed)
        raise
    finally:
        if watchdog is not None:
            watchdog.cancel()
            if watchdog.ident is not None:watchdog.join()
        conn.close()

def check_status(r,ready,published):
    """Correlate the actual response bytes, cool loop and published observation."""
    reads=r['status_reads']
    require(type(reads) is list and len(reads)>=2+len(r['attempts']),'missing private GET')
    last=r['child_launch']['after_ns']
    until=limit(r['client_started_ns'],r['ledger_row']['max_sec'])
    commits=sorted((end,t) for t,(_,end) in published.items())
    done=[e for e,_ in commits]
    def unpack(record,path,earliest,latest):
        start,end=record['start_ns'],record['end_ns']
        wire=record['wire']
        raw=wire['raw'].encode()
        require(set(record)=={'start_ns','end_ns','wire','path'} and path==record['path']
                and checks.ordered_span(start,end) and earliest<=start and end<=latest
                and end<min(start+5*NS,until) and 0<len(raw)<=LIMIT and same(wire,delivery(raw)),
                'unbound private status delivery')
        obj=strict_json(raw)
        if path=='/health':
            slot_policy.health(obj,r['slot_width'])
            frame=obj['temperature']
            # A GET may race an atomic frame replacement. It may never
            # return an inode superseded before the request was opened.
            i=bisect_right(done,start)
            require(type(frame) is list and len(frame)==5 and all(type(x) is int for x in frame)
                    and frame[-1] in published and same(published[frame[-1]][0],frame)
                    and (not i or commits[i-1][1]<=frame[-1])
                    and published[frame[-1]][1]<=end<=frame[-1]+750_000_000,
                    'unverified GET frame')
        return obj
    a=unpack(reads[0],'/health',last,r['health_observed_ns'])
    b=unpack(reads[1],'/v1/models',r['health_observed_ns'],r['ready_ns'])
    require(same(a,ready['health']) and same(b,ready['models']),'different READY responses')
    last=r['collection_interval_ns'][0]
    i=2
    for wave in r['attempts']:
        while True:
            require(i<len(reads),'no status before dispatch')
            frame=unpack(reads[i],'/health',last,wave['start_ns'])['temperature']
            last=reads[i]['end_ns']
            i+=1
            if not frame[3] and frame[0]<=65 and frame[1]<=74 and frame[2]<=118:
                require(same(frame,wave['temperature']),'cool health differs from admission')
                break
            last+=300_000_000
        last=wave['end_ns']
    require(i==len(reads),'unbound status after private cohort')

def current(published,frame,when):
    """Keep admission conservative if a hotter sample arrived during fan-out."""
    for t,(sample,committed) in published.items():
        if t>frame[-1] and committed<=when:
            checks.admitted(sample,when)

class Active:
    """Keep the live sockets reachable even after HTTPConnection detaches."""
    def __init__(self):
        self.lock=threading.Lock()
        self.abort=threading.Event()
        self.sockets=set()
        self.failure=None
    def add(self,sock):
        with self.lock:
            require(not self.abort.is_set(),'cohort cancelled before connect')
            self.sockets.add(sock)
    def remove(self,sock):
        with self.lock:self.sockets.discard(sock)
    def stop(self,cause):
        with self.lock:
            if self.failure is None:self.failure=cause
            self.abort.set()
            opened=list(self.sockets)
        for sock in opened:stop_socket(sock)

def name(index,i):
    return f'caller-{index}-{i}.json'

def envelope(item,index,width):
    """Reject a wrong or partial bounded reply even before native drain."""
    data=item['body']
    key=checks.identity(data)
    first=checks.ledger.FIRST+index*width
    require(first<=key<first+width and
            set(data)=={'id','created','model','object','choices','token_ids','timings','usage'}
            and type(data['id']) is str and re.fullmatch('cmpl-[0-9a-f]{32}',data['id'])
            and type(data['created']) is int and data['created']>0 and
            data['model']=='hy4.1-flash' and data['object']=='text_completion',
            'foreign or incomplete completion')
    n=len(item['request']['prompt'])
    m=item['request']['max_tokens']
    ids=data['token_ids']
    choices=data['choices']
    require(m==12 and type(ids) is list and len(ids)==m and
            all(type(t) is int and 0<=t<120832 and t not in checks.ledger.STOP for t in ids) and
            same(data['usage'],dict(prompt_tokens=n,completion_tokens=m,total_tokens=n+m,
                 prompt_tokens_details=dict(cached_tokens=0))) and
            type(choices) is list and len(choices)==1 and type(choices[0]) is dict and
            set(choices[0])=={'index','text','finish_reason'} and type(choices[0]['text']) is str and
            same(choices[0]['index'],0) and choices[0]['finish_reason']=='length',
            'wrong fixed-length completion')
    tm=data['timings']
    expected=dict(native_request=str(key),rounds=11,reused_tokens=0,
                  prefix_source='miss',drafts_offered=0,drafts_taken=0)
    require(all(same(tm.get(k),v) for k,v in expected.items()),'unexpected raw counters')
    # Fail the whole wave as soon as the wire itself contradicts A4.
    # Full binding to the observed native clocks still occurs after drain.
    for k,digits in (('queue_ms',3),('first_token_ms',2),('decode_ms',None)):
        v=tm.get(k)
        require(type(v) is float and math.isfinite(v) and v>=0 and
                (digits is None or v==round(v,digits)),'invalid reply timing '+k)
        expected[k]=v
    p=tm.get('prompt_ms')
    require(type(p) is int and p>=0,'invalid reply timing prompt_ms')
    expected['prompt_ms']=p
    if p:expected['prompt_tokens_per_second']=round(1000*n/p,1)
    if tm['decode_ms']:
        rate=1000*(m-1)/tm['decode_ms']
        require(math.isfinite(rate),'unrepresentable decode rate')
        expected['tokens_per_second']=round(rate,1)
    require(same(tm,expected),'incomplete or inconsistent timing envelope')
    return key,data['id']

def run(c,index,batch):
    width=len(batch)
    until=limit(c.started_ns,c.a.seconds)
    cost=budget(batch)
    items=[dict(case=q.identity(),request=q.request()) for q in batch]
    intent=f'dispatch-{index}.json'
    write(c.a.out/intent,items)
    c.bind(intent)
    ready=threading.Barrier(width+1)
    launch=threading.Barrier(width+1)
    active=Active()
    keys,ids=set(),set()
    def cancel(cause):
        active.stop(cause)
        ready.abort()
        launch.abort()
    frame=None
    def exchange(i):
        item=items[i]
        conn=None
        sock=None
        watchdog=None
        observed={}
        try:
            raw=json.dumps(item['request'],allow_nan=False).encode()
            ready.wait(5)
            launch.wait(max(0,(until-time.monotonic_ns())/NS))
            require(not active.abort.is_set() and c.server.poll() is None,'unavailable before dispatch')
            conn=http.client.HTTPConnection('127.0.0.1',c.port,timeout=.5)
            conn.connect()
            sock=conn.sock
            active.add(sock)
            left=(until-time.monotonic_ns())/NS
            require(left>0,'expired before dispatch')
            conn.sock.settimeout(left)
            watchdog=threading.Timer(left,stop_socket,args=(conn.sock,))
            watchdog.start()
            item['start_ns']=time.monotonic_ns()
            permit(frame,item['start_ns'],until,cost)
            require(not active.abort.is_set(),'cohort cancelled before dispatch')
            sent=item['outbound']=request_wire(raw)
            sent['call_ns']=time.monotonic_ns()
            permit(frame,sent['call_ns'],until,cost)
            conn.request(sent['method'],sent['path'],raw,sent['headers'])
            sent['return_ns']=time.monotonic_ns()
            with conn.getresponse() as r:
                sent['headers_ns']=time.monotonic_ns()
                item['wire']=response(r,observed)
            item['end_ns']=time.monotonic_ns()
            item['body']=strict_json(item['wire']['raw'].encode())
            verify(item,frame,until,cost)
            key,response_id=envelope(item,index,width)
            with active.lock:
                require(key not in keys and response_id not in ids,'duplicate private reply')
                keys.add(key)
                ids.add(response_id)
            return item
        except BaseException as e:
            cancel(e)
            item.update(error=repr(e),failed_ns=time.monotonic_ns(),observation=observed)
            raise
        finally:
            active.remove(sock)
            if watchdog is not None:
                watchdog.cancel()
                if watchdog.ident is not None:watchdog.join()
            if conn is not None:conn.close()
            write(c.a.out/name(index,i),item)
    def send(i):
        try:return exchange(i)
        except BaseException as e:
            # Covers journal and socket cleanup errors too. The main thread
            # may still be awaiting an earlier, stalled sibling.
            cancel(e)
            raise
    with ThreadPoolExecutor(width) as pool:
        try:
            futures=[pool.submit(send,i) for i in range(width)]
            ready.wait(5)
            frame=c.cool()
            start=time.monotonic_ns()
            permit(frame,start,until,cost)
            release=f'release-{index}.json'
            write(c.a.out/release,dict(start_ns=start,temperature=frame))
            c.bind(release)
            launch.wait(.5)
            results=[future.result() for future in futures]
        except BaseException as e:
            cancel(e)
            if active.failure is not e:raise active.failure
            raise
    end=time.monotonic_ns()
    require(end<until,'cohort ended during shutdown reserve')
    c.bind(*(name(index,i) for i in range(width)))
    return start,end,frame,results

def check_wave(c,index,batch,group,turns):
    start=c.report['client_started_ns']
    require(c.a.seconds==c.report['ledger_row']['max_sec'],'wrong lease budget')
    until=limit(start,c.a.seconds)
    cost=budget(batch)
    permit(group['temperature'],group['start_ns'],until,cost)
    require(type(group['end_ns']) is int and group['end_ns']<until and
            c.report['collection_interval_ns'][1]<until,'cohort beyond evidence window')
    def equal_file(file,payload):
        raw=(c.a.out/file).read_bytes()
        require(hashlib.sha256(raw).hexdigest()==c.frozen_files[file] and
                same(strict_json(raw),payload),'caller journal mismatch')
    equal_file(f'dispatch-{index}.json',[dict(case=q.identity(),request=q.request()) for q in batch])
    equal_file(f'release-{index}.json',dict(start_ns=group['start_ns'],temperature=group['temperature']))
    for i,turn in enumerate(turns):
        equal_file(name(index,i),turn)
        verify(turn,group['temperature'],until,cost)
        envelope(turn,index,len(batch))
