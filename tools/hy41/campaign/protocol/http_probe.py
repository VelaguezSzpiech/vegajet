# SPDX-License-Identifier: AGPL-3.0-only
"""Loopback-only HTTP instrumentation. External lifecycle belongs to live.Client."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import http.client
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

from workload import CHAT, MESSAGES, MODEL, PROFILES, ROOT, digest
from evidence import extract, numeric
from stream_events import read_stream, body as read_body
from compare import require
from canary import choose_port, write

clock = time.monotonic
MAX_BODY = 8 * 1024 * 1024


def get(port, path, strict):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
    try:
        conn.request('GET', path)
        with conn.getresponse() as r:
            require(r.status == 200, 'invalid local router response')
            return read_body(r,strict,65536)
    finally:
        conn.close()


def router_time(row,response):
    wait=response.getheader('X-VJ-Router-Queue-Ms')
    require((wait is not None)==(row['route']=='router'),'missing or unexpected router queue timing')
    row['router_queue_ms']=numeric(float(wait)) if wait is not None else 0
    require(row['router_queue_ms']<=row['headers_ms']+.001,'router queue outside HTTP envelope')


def refuse(port, route, ctx, probe, strict,observations=None):
    payload = dict(probe.payload)
    choice=payload.get('tool_choice')
    expected=dict(message='tool_retries must be 0, or 1 for a tool request',type='invalid_request_error')
    if probe.path==MESSAGES:
        require(isinstance(choice,dict),'missing Messages tool selection')
        choice=choice.get('type')
        envelope=dict(type='error',error=expected)
    else:
        require(probe.path==CHAT,'unknown decline endpoint')
        envelope=dict(error=dict(expected,param=None,code=400))
    require(choice=='none' and payload.get('tools') and type(payload.get('tool_retries')) is int
            and payload['tool_retries']==1,'decline control payload mismatch')
    if route == 'router':
        payload['vegajet_profile'] = PROFILES[ctx]
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
    body=json.dumps(payload).encode('ascii')
    row=dict(route=route,path=probe.path,label=probe.label,payload_sha256=digest(probe.payload),
             request_bytes=len(body),sent=clock())
    if observations is not None:
        observations.append(row)
    try:
        conn.request('POST', probe.path, body, {'Content-Type': 'application/json'})
        with conn.getresponse() as r:
            row.update(status=r.status,headers_ms=(clock()-row['sent'])*1000)
            lengths=r.headers.get_all('Content-Length',[])
            row['length_fields']=len(lengths)
            if len(lengths)==1 and lengths[0].isascii() and lengths[0].isdecimal() and len(lengths[0])<20:
                row['declared_bytes']=int(lengths[0])
            router_time(row,r)
            data = read_body(r,strict,65536,row)
            row['decline_sha256']=digest(data)
            require(r.status==400 and row['decline_sha256']==digest(envelope),
                    'missing intended tool retry rejection')
            row['decline_code']='tool_retries_without_active_tools'
            return row
    finally:
        conn.close()
        row['done']=clock()
        row['wall_ms']=(row['done']-row['sent'])*1000


def receipt(client, name, data):
    """Make every claim-bearing file immutable at creation, including router receipts."""
    write(client.a.out / name, data)
    client.bind(name)


@contextmanager
def attached(client, profiles, strict, *, exact_default=False):
    """Run the actual CLI in attachment mode. Never give it a backend launch command."""
    a = client.a
    port = choose_port(0)
    args = [sys.executable, '-IB', str(ROOT / 'vegajet-run'), 'router',
            '--host', '127.0.0.1', '--port', str(port), '--backend-port', str(client.port),
            '--profiles', str(profiles), '--attach-hy41-context', str(a.ctx),
            '--attach-hy41-weights', 'uncensored' if a.overlay else 'stock',
            '--attach-hy41-ready', str(a.out / 'ready.json')]
    if exact_default:
        # The frozen quality transport emits no router-specific JSON keys.
        # Select the identical greedy profile at attachment, before dispatch.
        args += ['--profile', PROFILES[a.ctx]]
    dry = strict(subprocess.check_output([*args, '--dry-run'], cwd=a.out, timeout=8))
    require(dry['attached_hy41_context'] == a.ctx and dry['backend_port'] == client.port
            and set(dry['routes'].values()) == {'hy41'}
            and dry['hy41_long_profiles'][PROFILES[a.ctx]] == a.ctx
            and (not exact_default or dry['profile'] == PROFILES[a.ctx]), 'wrong router configuration')
    receipt(client, 'router-plan.json', dict(argv=args, result=dry))
    with (a.out / 'router.log').open('xb') as log:
        proc = subprocess.Popen(args, cwd=a.out, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            until = min(client.end, clock() + 10)
            while clock() < until:
                require(proc.poll() is None, 'router failed to bind')
                try:
                    state = get(port, '/v1/status', strict)
                    break
                except ConnectionRefusedError:
                    time.sleep(.025)
            else:
                raise TimeoutError('router readiness timeout')
            require(state['attached_hy41_context'] == a.ctx and state['backend_port'] == client.port
                    and (not exact_default or state['profile'] == PROFILES[a.ctx])
                    and state['switch_count'] == 0, 'wrong attached port or target')
            yield port
            state = get(port, '/v1/status', strict)
            require(proc.poll() is None and state['switch_count'] == 0 and state['waiting_requests'] == 0
                    and state['attached_hy41_context'] == a.ctx and state['backend_port'] == client.port
                    and (not exact_default or state['profile'] == PROFILES[a.ctx])
                    and state['active_model'] == 'hy41' and state['active_context'] == a.ctx and state['active_slots'] == 1,
                    'attached router changed or did not serve')
            receipt(client, 'router-final.json', state)
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                code = proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
                raise
            require(code == 0 and client.server.poll() is None, 'router exit or leased server failure')
    client.bind('router.log')
    receipt(client, 'router-exit.json', dict(code=code, context=a.ctx, backend=client.port, port=port))


def request(client, route, port, probe, strict, start, ticket=None, stream=False, cancel=False,
            observations=None):
    remaining = client.end - clock()
    require(remaining > 1 and client.server.poll() is None, 'insufficient guarded lease time')
    payload = dict(probe.payload)
    if route == 'router':
        payload['vegajet_profile'] = PROFILES[client.a.ctx]
    if stream:
        payload['stream'] = True
    headers = {'Content-Type': 'application/json', 'Connection': 'close'}
    if ticket is not None:
        headers['X-VJ-Template-Key'] = ticket
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=remaining)
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
    sent = clock()
    row = dict(label=probe.label, lane=probe.lane, path=probe.path, route=route, stream=stream,
               payload_sha256=digest(probe.payload), request_bytes=len(body), sent=sent,
               client_queue_ms=(sent-start)*1000, cancelled=cancel)
    if observations is not None:
        observations.append(row)
    try:
        conn.request('POST', probe.path, body, headers)
        with conn.getresponse() as r:
            row.update(status=r.status, headers_ms=(clock()-sent)*1000)
            router_time(row,r)
            new_key = r.getheader('X-VJ-Template-Key')
            if stream:
                require(r.status == 200 and r.getheader('Content-Type') == 'text/event-stream',
                        'unexpected stream response')
                response = read_stream(r,sent,client.end,strict,row)
            else:
                response = read_body(r,strict,record=row)
    finally:
        conn.close()
        done = clock()
        row.update(done=done, wall_ms=(done-sent)*1000, arrival_wall_ms=(done-start)*1000)
    require(done < client.end, 'unguarded response time')
    if not cancel:
        extract(response, row, probe, strict)
    if probe.hit is not None and row['status'] == 200:
        require(new_key and ((new_key == ticket) == probe.hit), 'template bearer key scope mismatch')
    return row, new_key


def batch(client, route, port, probes, strict, concurrent, keys=None, stream=False, cancel=False,
          observations=None):
    """Every request arrives together. Sequential time includes deliberate caller-side waiting."""
    keys = [None] * len(probes) if keys is None else keys
    require(len(probes) == len(keys), 'missing private key')
    def send(i):
        if concurrent:
            gate.wait(timeout=5)
        return request(client, route, port, probes[i], strict, start[0], keys[i], stream, cancel,
                       observations)
    if concurrent:
        start = []
        gate = threading.Barrier(len(probes), action=lambda: start.append(clock()))
        with ThreadPoolExecutor(max_workers=len(probes)) as pool:
            result = list(pool.map(send, range(len(probes))))
    else:
        start = [clock()]
        result = [send(i) for i in range(len(probes))]
    rows, tickets = zip(*result, strict=True)
    wall = max(row['done'] for row in rows) - start[0]
    return list(rows), list(tickets), wall
