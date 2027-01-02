#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Collect HTTP evidence from one sealed certification server on an exclusive TP3 lease."""
import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
PROJECT=Path('/srv/dev/projects/hy41-flash')
ROOT=Path('/srv/dev-bulk/builds/hy41')
PACK=ROOT/'prod/live'
BUILD=PACK/'build/engines/hy41'
sys.path.insert(0,str(HERE.parent/'determinism'))
from cases import boundary, Case, raw_cases
from compare import compare, read_trace, require
from canary import choose_port, write, sha
import attest
import drain
import proposals
import slot_policy
from transcript import (admission_frame, clear_queue, readiness, prefix_series, prefix_scope,
                        prefix_record, same, REPLAY_HOST, weight_health, weight_kind)
SOURCE_SHA=sha(Path(__file__))

def live_observers(pack,pin):
    """Bind the two current observers at admission without changing offline replay."""
    index=pack/'live.sha256'
    require(pack.is_absolute() and index.is_file() and index.resolve()==index,
            'unsealed observer manifest path')
    raw=index.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==pin and raw.endswith(b'\n'),
            'changed observer manifest')
    members={}
    field=re.compile(rb'([0-9a-f]{64})  ([!-~]+)')
    for row in raw[:-1].split(b'\n'):
        m=field.fullmatch(row)
        require(m and m[2] not in members and
                not {b'',b'.',b'..'}.intersection(m[2].split(b'/')),
                'ambiguous observer manifest')
        members[m[2]]=m[1]
    for name,digest in (('telemetry.py',slot_policy.TELEMETRY),
                        ('build/engines/hy41/guarded.py',attest.PAIRED_GUARD)):
        source=pack/name
        require(members.get(name.encode())==digest.encode() and source.is_file() and
                source.resolve()==source and sha(source)==digest,
                'historical or changed observer, offline replay only')

def clean_health(h,a):
    weight_health(h,getattr(a,'pin',None),not a.overlay)
    width=slot_policy.width_of(a)
    slot_policy.health(h,width)
    for k,v in dict(status='ok',model='hy4.1-flash',context=a.ctx,active_slots=width,
                    weights='uncensored' if a.overlay else 'stock').items():
        require(h.get(k)==v,'health mismatch '+k)
    f=h['temperature']
    require(len(f)==5 and all(type(v) is int for v in f) and
            0<f[0]<72 and 0<f[1]<81 and 0<f[2]<126 and f[3] in (0,1) and
            0<=time.monotonic_ns()-f[4]<=750_000_000,'unsafe health frame')
    return f

def preflight(a):
    prefix_scope(a)
    require(not os.getenv('GPUQ_JOB_ID') and not os.getenv('GPUQ_CARDS'),'no nesting')
    require(os.getuid()>0,'use authorized workstation account')
    live_observers(PACK,a.pin)
    require(sha(BUILD/'guarded.py')==attest.PAIRED_GUARD,'historical supervisor is for offline replay only')
    slot_policy.inventory(a,PACK)
    subprocess.run([PACK/'serve.sh','check'],check=True,timeout=45)
    require('prod' in (PROJECT/'lanes.cards').read_text().splitlines(),'prod is parked')
    subprocess.run([sys.executable,'-B',PROJECT/'loop.py','gate','prod','-'],cwd=PROJECT,check=True)
    subprocess.run(['vj','check','hy41','-c','0,1,2','--',str(PACK/'serve.sh'),'check'],
                   cwd=PROJECT/'prod/work',check=True,timeout=45)
    pre=subprocess.run(['gpuq','explain','--cards','0,1,2'],stdout=subprocess.PIPE,timeout=10)
    state=drain.strict_json(pre.stdout)
    write(a.out/'prequeue.json',state)
    if pre.returncode or not clear_queue(state):
        print('NO SUBMISSION',state.get('result'),state.get('blocked_by'),flush=True)
        raise SystemExit(75)
    for u in ('gpuq-safety','vifted','mi50-guard','mi50-vrmem1-watch'):
        subprocess.run(['systemctl','is-active','--quiet',u],check=True,timeout=5)
    sys.path.insert(0,str(BUILD))
    from guarded import Watch
    w=Watch()
    for i in range(3):
        if not w.publish(a.out/'ready.frame'):
            print('NO SUBMISSION waiting for cooldown',w.peaks,flush=True)
            raise SystemExit(76)
        if i<2:time.sleep(.25)
    a.admission_hashes={p:sha(a.out/p) for p in ('prequeue.json','ready.frame')}

class Client:
    def __init__(self,a):
        self.aligned=prefix_scope(a)
        self.prefix_sent=0
        self.initial_pin=a.pin
        self.width=slot_policy.width_of(a)
        self.a=a
        self.log=a.out/'server.log'
        self.port=choose_port(0)
        self.server=None
        self.started_ns=time.monotonic_ns()
        self.started_epoch_ns=time.time_ns()
        self.started=self.started_ns/1e9
        self.end=self.started+a.seconds-40
        self.report=dict(stage=a.stage,context=a.ctx,stock=not a.overlay,reset=a.reset,
            weight_kind=weight_kind(a.pin,not a.overlay),
            trace=a.trace,pack=a.pin,attempts=[],pairs=[],status='INCOMPLETE',
            client_started_s=self.started,client_started_ns=self.started_ns,
            client_started_epoch_ns=self.started_epoch_ns)
        self.controls={}
        self.trace_count=0
        self.frozen_events={}
        self.frozen_copy={}
        self.dfly_prompt=None
        self.frozen_files={}
        self._source_sha=SOURCE_SHA
        if self.width!=1:self.report['slot_width']=self.width

    def remember(self,name,case):
        require(name not in self.frozen_events,'duplicate native evidence')
        self.frozen_events[name]=attest.digest_trace(case)
        if not getattr(self.a,'g_replay',False):
            proposals.capture(self,name,case)

    def bind(self,*names):
        for name in names:
            require(name not in self.frozen_files,'rewritten evidence')
            self.frozen_files[name]=sha(self.a.out/name)

    def prefix_admit(self,path,payload,expect,index):
        require(self.initial_pin==self.a.pin and prefix_scope(self.a,self.report)==self.aligned,
                'changed prefix identity')
        require(sha(PACK/'live.sha256')==self.initial_pin and self.report['launch']['host']==REPLAY_HOST,
                'changed prefix launch')
        if payload is None:
            require(path in ('/health','/v1/models') and expect==200 and index is None,
                    'unexpected prefix endpoint')
            return
        require(type(index) is int and index==self.prefix_sent==len(self.report['attempts'])<5
                and path=='/v1/completions' and expect==200
                and same(payload,prefix_series()[index].request()),'out of scope prefix request')
        self.prefix_sent+=1

    def request(self,path,payload=None,expect=200,*,prefix_index=None):
        if self.width!=1:
            require(payload is None and expect==200 and prefix_index is None and
                    path in ('/health','/v1/models'),'unexpected private observer request')
            return self.status_reader(self,path)
        if self.aligned:self.prefix_admit(path,payload,expect,prefix_index)
        require(self.server.poll() is None,'server exited between requests')
        remaining=self.end-time.monotonic()
        require(remaining>1,'insufficient time for request')
        c=http.client.HTTPConnection('127.0.0.1',self.port,
              timeout=min(remaining,5 if payload is None else self.a.seconds))
        try:
            if payload is None:c.request('GET',path)
            else:c.request('POST',path,json.dumps(payload).encode(),
                           {'Content-Type':'application/json','Connection':'close'})
            r=c.getresponse()
            body=r.read(8*1024*1024+1)
            require(len(body)<=8*1024*1024,'oversized response')
            if r.status!=expect:
                raise ValueError(f'HTTP {r.status} for {path}: {body[:240]!r}')
            return drain.strict_json(body)
        finally:c.close()

    def ready(self):
        marker=f'ready on http://127.0.0.1:{self.port}, context {self.a.ctx}, '+(
               'uncensored' if self.a.overlay else 'stock')+' weights'
        with self.log.open(errors='replace') as f:
            buf=''
            while time.monotonic()<min(self.end,self.started+270):
                require(self.server.poll() is None,'service exited before READY')
                buf+=f.read()
                if marker in buf.splitlines():
                    rows=[drain.strict_json(line[len('HY41 live '):]) for line in buf.splitlines()
                          if line.startswith('HY41 live ')]
                    require(len(rows)==1 and rows[0]['job'] and rows[0]['host']==sha(BUILD/'hy41_flash'),
                            'no matching TP3 server identity')
                    self.report.update(job=rows[0]['job'],launch=rows[0])
                    health=self.request('/health')
                    observed=time.monotonic_ns()
                    clean_health(health,self.a)
                    require(health['waiting']==0,'unexpected traffic')
                    models=self.request('/v1/models')
                    readiness(health,models,self.a.ctx,self.a.overlay,self.width)
                    mono=time.monotonic_ns()
                    clock=dict(client_started_s=self.started,client_started_ns=self.started_ns,
                               client_started_epoch_ns=self.started_epoch_ns,
                               health_observed_ns=observed,
                               ready_ns=mono,ready_epoch_ns=time.time_ns(),
                               ready_seconds=(mono-self.started_ns)/1e9)
                    if 'submitted_ns' in self.report:clock['submitted_ns']=self.report['submitted_ns']
                    self.report.update(clock)
                    write(self.a.out/'ready.json',dict(health=health,models=models,launch=rows[0],clock=clock))
                    self.bind('ready.json')
                    return
                time.sleep(.25)
        raise TimeoutError('HY41 readiness timeout')

    def cool(self):
        while time.monotonic()<self.end:
            h=self.request('/health')
            f=clean_health(h,self.a)
            require(h['waiting']==0,'unexpected pending request')
            if not f[3] and f[0]<=65 and f[1]<=74 and f[2]<=118:return f
            time.sleep(.3)
        raise TimeoutError('insufficient lease time after cooling')

    def turn(self,case):
        a=self.a
        if self.aligned:
            require(self.prefix_sent==len(self.report['attempts'])<5 and
                    type(case) is Case and case==prefix_series()[self.prefix_sent],
                    'wrong prefix input or order')
        if a.stage=='dfly' and case.drafts:
            require(self.dfly_prompt is None,'unexpected second neural canary')
            self.dfly_prompt=tuple(case.prompt)
        payload=case.request()
        ident=case.identity()
        record=dict(**ident,temperature=self.cool())
        require(self.end-time.monotonic()>len(case.prompt)/110+case.budget/30+4,
                'insufficient guarded lease time for requested turn')
        t=time.monotonic()
        require(0<=round(t*1e9)-record['temperature'][4]<=750000000,
                'admission expired before request')
        r=self.request('/v1/completions',payload,**({'prefix_index':self.prefix_sent} if self.aligned else {}))
        ids=r['token_ids']
        record.update(start=t,wall=time.monotonic()-t,ids=ids,usage=r['usage'],timings=r['timings'],
                      finish=r['choices'][0]['finish_reason'])
        idx=len(self.report['attempts'])
        self.report['attempts'].append(record)
        require(len(ids)==case.budget and record['finish']=='length' and
                all(type(i) is int and 0<=i<120832 and i not in (120000,120025) for i in ids),
                'incomplete fixed-length control or unexpected stop ID')
        n=len(case.prompt)
        usage=r['usage']
        tm=r['timings']
        require(usage['prompt_tokens']==n and usage['completion_tokens']==len(ids)
                and usage['total_tokens']==n+len(ids) and
                usage['prompt_tokens_details']['cached_tokens']==tm['reused_tokens'],'usage mismatch')
        if case.expected_miss or case.cache=='off':
            require(tm['prefix_source']=='miss' and tm['reused_tokens']==0,'unexpected reuse')
        if not case.drafts:
            require(tm['drafts_taken']==tm['drafts_offered']==0 and tm['rounds']==len(ids)-1,
                    'unexpected draft work')
        if a.trace:
            with self.log.open(errors='replace') as f:traces=read_trace(f)
            self.trace_count+=1
            require(len(traces)==self.trace_count,'missing trace or unrelated generation')
            key=next(reversed(traces))
            b=traces[key]['begin']
            record['native_case']=key
            for k,v in dict(input=ident['input'],prompt=n,budget=case.budget,context=a.ctx,
                     kv=8 if a.ctx==262144 else 5,drafts=int(case.drafts),cache=case.cache,
                     reset=int(a.reset),detail=int(a.trace==2),reused=tm['reused_tokens'],
                     source=tm['prefix_source']).items():
                require(b[k]==v,f'trace mismatch {k}: {b[k]} vs {v}')
            tr=traces[key]
            if self.aligned:prefix_record(idx,record,tr)
            require(ids==[x['id'] for x in tr['rows']] and tr['end']['reason']==record['finish']
                    and tr['end']['offered']==tm['drafts_offered'] and
                    tr['end']['taken']==tm['drafts_taken'],'wire/native mismatch')
            self.remember(key,tr)
            group=(ident['sha256'],case.budget)
            if group in self.controls:
                left,base=self.controls[group]
                v=compare(base,tr)
                v.update(control=left,label=case.label,n=n,commits_required=True)
                self.report['pairs'].append(v)
                print('pair',left,case.label,v['commits_match'],v['first_difference'],flush=True)
            else:self.controls[group]=(case.label,tr)
        write(a.out/f'turn-{idx:03}.json',record)
        self.bind(f'turn-{idx:03}.json')
        print(case.label,n,round(record['wall'],2),'s',tm['prefix_source'],tm['reused_tokens'],
              'offered',tm['drafts_offered'],'accepted',tm['drafts_taken'],flush=True)
        return record

    def finish(self):
        drain.finish(self,PACK,write)

    @contextmanager
    def opened(self):
        a=self.a
        live_observers(PACK,a.pin)
        require(self.initial_pin==a.pin==sha(PACK/'live.sha256') and
                prefix_scope(a,self.report)==self.aligned,'unbound campaign launch')
        if self.aligned:
            require(not self.report['attempts'] and self.prefix_sent==0 and
                    sha(BUILD/'hy41_flash')==REPLAY_HOST,'stale prefix client or wrong host')
        cmd=[str(PROJECT/'card.sh'),'live',str(a.seconds),'30','--',str(PACK/'serve.sh'),
             str(self.port),str(a.ctx)]
        if not a.overlay:cmd+=['--stock']
        if a.reset:cmd+=['--reset-far-padding']
        if a.trace:cmd+=['--trace-committed',str(a.trace)]
        if a.prefix_ram:cmd+=['--prefix-ram']
        if getattr(a,'g_replay',False):cmd+=['--g-replay']
        if getattr(a,'hy41_decode',None):cmd+=['--hy41-decode',a.hy41_decode]
        require(slot_policy.width_of(a)==self.width,'changed private slot selector')
        if self.width!=1:cmd+=['--slot-width',str(self.width)]
        self.report.update(command=cmd,source_sha256=sha(Path(__file__)),
                           input_hashes=attest.manifest(self,PROJECT,PACK,HERE))
        write(a.out/'plan.json',self.report)
        self.bind('ready.frame','prequeue.json','plan.json')
        asked=[]
        interruptible=False
        def stop(s,frame):
            if not asked:
                asked.append(s)
                if interruptible:raise InterruptedError(f'interrupted {s}')
        previous={}
        try:
            for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP,signal.SIGALRM):
                previous[sig]=signal.signal(sig,stop)
            signal.alarm(a.seconds-30)
            with self.log.open('xb') as f:
                # Check the decision and its immutable sample at the last
                # pre-submit boundary. A busy client must repeat preflight.
                live_observers(PACK,a.pin)
                if b'HY41 channel ' in (PACK/'server.py').read_bytes():
                    for name in ('prequeue.json','ready.frame'):
                        require(sha(a.out/name)==self.frozen_files[name]==
                                getattr(a,'admission_hashes',{}).get(name),
                                'changed or missing preflight '+name)
                    require(clear_queue(drain.strict_json((a.out/'prequeue.json').read_bytes())),
                            'lost TP3 eligibility')
                    sample=admission_frame((a.out/'ready.frame').read_bytes())
                    submitted=self.report['submitted_ns']=time.monotonic_ns()
                    require(sample+2_000_000<=self.started_ns<=submitted<=sample+750000000,
                            'stale prequeue frame before submission')
                if asked:raise InterruptedError(f'interrupted before launch {asked[0]}')
                require(self.initial_pin==sha(PACK/'live.sha256')==a.pin and
                        slot_policy.width_of(a)==self.width and
                        prefix_scope(a,self.report)==self.aligned,'changed pack before submission')
                self.server=subprocess.Popen(cmd,cwd=PROJECT/'prod/work',stdout=f,stderr=subprocess.STDOUT,
                    start_new_session=True,stdin=subprocess.DEVNULL,env=dict(os.environ,VJ_LANE='prod'))
                interruptible=True
                if asked:raise InterruptedError(f'interrupted during launch {asked[0]}')
                self.ready()
                began=time.monotonic_ns()
                try:
                    yield self
                finally:
                    # Preserve the last monitored interval even on request
                    # failure, interrupted streaming, or a failed assertion.
                    interruptible=False
                    self.report['collection_interval_ns']=[began,time.monotonic_ns()]
        except BaseException as e:
            interruptible=False
            self.report['error']=repr(e)
            raise
        finally:
            interruptible=False
            signal.alarm(0)
            if self.server:
                try:
                    self.finish()
                except Exception as e:
                    drain.failure(self.report,'unexpected shutdown failure',e)
                try:
                    self.report['final_ns']=time.monotonic_ns()
                    self.report['wall']=(self.report['final_ns']-self.started_ns)/1e9
                    live_observers(PACK,a.pin)
                    attest.validate(self,self.log.read_text(errors='replace'),PROJECT,PACK,HERE)
                except Exception as e:
                    drain.failure(self.report,'verify full run',e)
            try:
                self.report['final_ns']=time.monotonic_ns()
                self.report['wall']=(self.report['final_ns']-self.started_ns)/1e9
                if self.report.get('status') in ('COLLECTED','OBSERVATION_ONLY'):
                    try:attest.published(self.report)
                    except Exception as e:drain.failure(self.report,'publication chronology',e)
                staged=a.out/'.pending.json'
                write(staged,self.report)
                # The last interrupt check closes the run. Only publish a
                # fully serialized file, and never replace an existing run.
                if asked:
                    drain.failure(self.report,'interrupted',asked[0])
                    staged.unlink()
                    write(staged,self.report)
                os.link(staged,a.out/'live.json')
                staged.unlink()
            finally:
                for sig,handler in previous.items():signal.signal(sig,handler)
            print('record',self.report['status'],a.out,flush=True)

def series(a):
    if a.stage=='dfly':
        sys.path.insert(0,str(BUILD))
        from hy41_text import Tokenizer
        source=("Write only the completed Python module for reading a bounded integer CSV stream, "
                "handling blank rows, field errors and CRLF, then write parameterized tests.\n"
                "from __future__ import annotations\nimport csv\nfrom typing import Iterator, TextIO\n\n"
                "def parse_records(stream: TextIO, limit: int) -> Iterator[tuple[int, int]]:\n"
                "    if limit < 0:\n        raise ValueError(")
        ids=tuple(Tokenizer(str(BUILD/'tokenizer.json')).encode(source))
        for i,d in enumerate((False,True,False)):
            yield Case('dfly',f'code-{i}',ids,d,'off',64)
    if a.stage=='raw64':
        for name in ('cold','repeat'):
            yield Case('raw64',name,(44,13,22,17,46,16,92,881)*8192,False,'off',24)
    if a.stage=='prefix':
        yield from prefix_series()
    if a.stage=='raw8':
        yield Case('raw8','first-8192',(44,13,22,17,46,16,92,881)*1024,False,'off',12)
    if a.stage=='tails8':
        for n in (8192,8191,8191,8192):
            yield Case('tails8',f'raw-{n}',((44,13,22,17,46,16,92,881)*1024)[:n])
    if a.stage=='order':
        for n in (2633,3497,2633,2048,3497):
            yield Case('order',f'order-{n}',boundary(n))
    if a.stage in ('historical','edges'):
        for c in raw_cases():
            if c.process==a.stage:yield c
    if a.stage=='traffic':
        for c in raw_cases():
            if c.process==a.process:yield c
    if a.stage=='8k':
        for i,d in enumerate((False,True,False)):
            yield Case('8k',f'8k-{i}',(44,13,22,17,46,16,92,881)*1024,d,'off',128)

def options(stages=None):
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--pin',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ctx',type=int,choices=[262144,524288,1048576],required=True)
    p.add_argument('--overlay',action='store_true')
    p.add_argument('--stage',choices=stages or ['order','historical','edges','traffic','8k','raw8','tails8','prefix','raw64','dfly'],required=True)
    p.add_argument('--process')
    p.add_argument('--seconds',type=int,required=True)
    p.add_argument('--trace',type=int,choices=(1,2))
    p.add_argument('--reset',action='store_true')
    p.add_argument('--prefix-ram',action='store_true')
    return p

def initialize(a):
    prefix_scope(a)
    require(180<=a.seconds<=21600,'invalid lease limit')
    parent=ROOT/'cert-1229-1229'
    require(a.out.is_absolute() and a.out.parent.resolve()==parent.resolve()
            and re.fullmatch('[a-z0-9][a-z0-9_-]{1,63}',a.out.name),'new private campaign output required')
    a.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    preflight(a)
    return Client(a)

def main():
    a=options().parse_args()
    turns=list(series(a))
    require(turns and a.trace,'need defined controls with committed tracing')
    limit=65536 if a.stage=='raw64' else 8192
    require(all(len(c.prompt)<=limit and (c.cache!='ram' or a.prefix_ram) for c in turns),'invalid phase')
    if a.stage=='raw64':
        require(a.ctx==1048576 and a.reset and a.trace==1 and 1500<=a.seconds<=1800,
                '64K needs a native Q5 allocation, trace 1 and enough time for two reads')
    if a.stage in ('prefix','8k','tails8','dfly','historical','order','edges','traffic'):
        require(a.reset,'repetition requires the reader padding fix')
    replay=prefix_scope(a)
    client=initialize(a)
    report=client.report
    report.update(expected_turns=len(turns),require_pairs=a.stage not in ('raw8',))
    with client.opened():
        for c in turns:
            observation=client.turn(c)
            t=observation['timings']
            if c.label=='live-hit':
                require((t['prefix_source'],t['reused_tokens'])==(
                    ('snapshot',2560) if replay else ('live',2632)),'absent or short live reuse')
            if c.label=='ram-hit':
                require(t['prefix_source']=='ram' and t['reused_tokens']==(2560 if replay else 2624),
                        'absent or short RAM hit')
            if a.stage in ('8k','dfly') and c.drafts:
                require(t['drafts_offered']>0 and t['drafts_taken']>0,'no accepted speculative proposals')
    return 0 if report['status'] in ('COLLECTED','OBSERVATION_ONLY') else 1

if __name__=='__main__':sys.exit(main())
