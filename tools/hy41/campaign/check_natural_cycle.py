#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Integrated, noncreditable authorization and native replay over sentinel-only task IDs.

The observer itself is exercised separately by check_channel.py. Here the
external lease clock is simulated only in memory. All stored live.json files
remain marked FIXTURE, drained=false and are rejected by the live reader.
"""
import argparse
from contextlib import redirect_stdout
from copy import copy
from pathlib import Path
import json
import random
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent/'tasks'))
import offline
import collect
import natural
from check_collision import crossing
from common import (BUCKET, Q08_NUM, Q08_PAYLOAD, bind, canonical, digest, identities,
                    localhost, paired, require, reviewed, strict_json, write)
from suite import Case
from workload import READ
from inventory import Inventory
from transcript import Q08_SEALS
from pack_identity import RAS_NUM

SCOPE='SYNTHETIC SENTINEL AUTHORIZATION ONLY'
NAMES=('pilot-A','pilot-B','confirmation-A','confirmation-B')


def challenges(split):
    # No actual pilot or confirmation prompt or answer is delivered.
    order=list(range(60))
    random.Random(f'{natural.SEED}:natural:{split}').shuffle(order)
    cases=[None]*60
    for j,key in enumerate(order):
        kind=('fix','feature','reason','document','tool')[j//12]
        tool=kind=='tool'
        cases[key]=Case(id=f'sentinel-{split}-{j}',kind=kind,
              prompt=f'Sentinel {split} / {j}. Return its tag in JSON.',
              reference=dict(tag=j),failure=dict(tag=-1),tools=[READ] if tool else [],
              steps=[('read',dict(path='src/main.py'),dict(ok=1)),
                     ('read',dict(path='src/δ.py'),dict(ok=2))] if tool else [])
    return cases


class Responses(offline.ScriptedHTTP):
    def prepare(self,case,slot):
        super().prepare(case,slot)
        require(case.id.startswith('sentinel-'),'unexpected real task')
        self.index=int(self.case.id.rsplit('-',1)[1])
        self.control=slot['arm'] in ('high','stock')
        self.mode='wrong' if (self.index<24 if self.control else self.index==26) else 'reference'

    def trace(self, prompt, output, budget):
        if self.control or self.index!=25:
            return super().trace(prompt,output,budget)
        # A length-capped response has no EOS. Preserve three-rank bits,
        # the entire 4096-ID stream and the 4095 post-seed rounds.
        require(budget==4096 and len(prompt)<512,'wrong length-cap fixture')
        self.serial+=1
        name=f'synthetic-{self.serial}'
        self.repeat,=self.renderer.tok.encode('x')
        require(self.repeat<40320,'wrong synthetic first-rank token')
        tag=offline.fingerprint(tuple(prompt))[1]
        with self.c.log.open('a') as log:
            print(f'HY41V2 BEGIN case={name} input={tag} prompt={len(prompt)} context=262144 budget={budget} '
                  f'kv=8 drafts=1 reused=0 source=miss cache=off reset=1 detail=0',file=log)
            for i in range(budget):
                print(f'HY41V2 ROW case={name} at={len(prompt)+i} id={self.repeat} r0=3f800000:{self.repeat} '
                      'r1=00000000:40320 r2=00000000:80576',file=log)
            print(f'HY41V2 END case={name} count={budget} reason=length offered=0 taken=0',file=log)
            offline.raw_counters(log,(offline.BUILD/'arm.txt').read_text().strip(),name,budget)

    def __call__(self, port, path, deadline, body=None):
        if path=='/health':
            health=super().__call__(port,path,deadline,body)
            if self.c.a.pin==Q08_NUM:
                health.update(overlay_sha256=Q08_PAYLOAD if self.c.a.overlay else None)
            return health
        if self.control and self.index==58 and self.step==1:
            self.mode='malformed'
        result=super().__call__(port,path,deadline,body)
        if not self.control and self.index==25:
            result['choices'][0].update(text='x'*4096,finish_reason='length')
            result['usage'].update(completion_tokens=4096,total_tokens=result['usage']['prompt_tokens']+4096)
            result['timings']['rounds']=4095
            result['token_ids']=[self.repeat]*4096
        return result


def last_control_turn(step):
    producer=localhost.exchange
    return producer.index==59 and producer.control and producer.step==step


def model_observer(root):
    # Treat a synthetic fixture as a unit-test input to the *outer* aggregation
    # only after the actual offline collector and independent grade replay.
    original=collect.prior
    class TestInventory(Inventory):
        def __init__(self,identity):
            super().__init__(identity,root/'journal')

        @staticmethod
        def closure(claim,folder):
            info=Inventory.closure(claim,folder)
            if not (folder/'live.json').exists():
                require(folder.parent==root and folder.name=='confirmation-B' and
                        'terminal-119-native.json' in info['inventory'] and not info['normal'],
                        'unexpected interrupted sentinel group')
                return info
            header=strict_json((folder/'live.json').read_bytes())
            require(folder.parent==root and folder.name in NAMES and not info['normal'] and
                    header['status']=='FIXTURE' and header['drained'] is False and
                    header['scope']=='SYNTHETIC CPU ONLY' and header['campaign_claim']==digest(claim),
                    'attempt to simulate a real launch')
            return dict(info,scope=SCOPE,normal=True,status='OBSERVATION_ONLY',job='sentinel-'+folder.name)

    def observer(folder,identity,slots,offline=False,replay=None):
        require(not offline and folder.parent==root and folder.name in NAMES,'real data prohibited')
        rows,report=original(folder,identity,slots,offline=True,replay=replay)
        require(report['scope']=='SYNTHETIC CPU ONLY' and all(r['id'].startswith('sentinel-') for r in rows),
                'unmarked control')
        epoch=1000+NAMES.index(folder.name)*1000
        wall=1+sum(r['end_to_end_s'] for r in rows)
        require(wall<990,'control chronology')
        return rows,dict(report,job='sentinel-'+folder.name,status='OBSERVATION_ONLY',
                         wall=wall,ledger_row=dict(created=epoch,changed=epoch+int(wall)+1),
                         client_started_ns=0,client_started_epoch_ns=epoch*10**9,final_ns=round(wall*1e9))
    return TestInventory,observer


def args(root,split,count,**kw):
    folders=[root/(split+'-'+x) for x in ('A','B')][:count]
    q08=(root/'sentinel').read_text()=='q08\n'
    if q08:
        kw.update(pin=Q08_NUM,overlay=(split=='pilot')==(count==1))
    else:
        kw.update(pin=RAS_NUM)
    return offline.options(root/(split+'-report.json'),'Q08' if q08 else 'T01-direct',count=60,blocks=1,
                           split=split,quality_only=True,resume=folders,
                           pilot_runs=[root/'pilot-A',root/'pilot-B'] if split=='confirmation' else [],**kw)


def base_identity(a):
    archive=reviewed(a.pin)['archive']
    return identities(archive/'build/engines/hy41',archive/'assets.json',a)


def simulate(root,group,collision,fault,step):
    split,stage=group.split('-')
    a=args(root,split,int(stage=='B'))
    a.out=root/group
    identity=collect.authorize(a,base_identity(a))
    slots,done,inputs=collect.gather(a,identity,regrade=True)
    selected=collect.remaining(a,slots,done)
    journal=collect.Inventory(identity)
    claim=journal.reserve(inputs,a.out,selected)

    class TestCollector(collect.Collector):
        def __init__(self,client,*p,**kw):
            client.report['campaign_claim']=digest(claim)
            super().__init__(client,*p,**kw)

    execute=bind(offline.execute,BUILD=reviewed(a.pin)['archive']/'build/engines/hy41',RAW5=a.pin,
                 identities=lambda *p:identity,gather=lambda *p:(slots,done,inputs),
                 Collector=TestCollector,ScriptedHTTP=Responses)
    try:
        with crossing(fault if split==collision else 'verified',enabled=lambda:last_control_turn(step)):
            rows,_,_=execute(a)
    except RuntimeError as exc:
        if not (fault=='binding' and split==collision and group=='confirmation-B' and
                str(exc)=='invalid held-out transport envelope'):
            raise
        from check_interrupted import validate
        retained=validate(a.out,step,119)
        closed=journal.close(claim)
        require(not closed['normal'] and len((a.out/'tasks.jsonl').read_text().splitlines())==59
                and len((a.out/'measurements.jsonl').read_text().splitlines())==59
                and not (a.out/'live.json').exists(),'interruption acquired grade credit')
        offline.rejected(lambda:journal.verify(inputs))
        offline.rejected(lambda:collect.complete_admission(a.out,{}))
        return dict(group=group,experiment=a.experiment,terminal=retained,authored_rows=59,
                    failed_close=True,quality_gain=False)
    require(len(rows)==60 and sum(r['cold'] for r in rows)==1 and rows[0]['cold'] and
            [r['ordinal'] for r in rows]==claim['selected'],'unexpected fixture group')
    # A complete set of rows published before the journal closes remains ineligible.
    offline.rejected(lambda:journal.verify(inputs))
    journal.close(claim)
    require(all(r['retries']==0 for r in rows),'unexpected synthetic retry')
    if rows[0]['arm'] in ('high','stock'):
        classification='render' if fault=='render' else 'unverified-transport'
        require(rows[58]['status']=='invalid' and rows[58]['calls']==1 and
                rows[58]['observations'][-1]['error']=='invalid_tool_output' and
                rows[59]['status']=='timeout' and rows[59]['calls']==step and
                rows[59]['deadline_class']==(classification if split==collision else 'session'),
                'tool terminal outcome lost')
        if split==collision and fault=='read':
            require(len(rows[59]['observations'])==step+1 and
                    rows[59]['observations'][step]['deadline_collision']['phase']=='read',
                    'lost pre-cleanup response failure')
    else:
        require(rows[25]['status']=='length' and rows[25]['generated']==4096 and
                rows[25]['observations'][0]['eos'] is None,'length-capped output concealed')
    if stage=='A':
        interim=args(root,split,1)
        private=[]
        bind(collect.summarize,write=lambda file,result:private.append(result))(interim,identity)
        require(private==[dict(count=60,expected=120,status='INCOMPLETE',eligible_for_confirmation=False,
                        quality_gain=False,timing_promotion=False,promotion=False)],
                'interim comparison disclosed outcomes')
        # A foreign arm, pin or diagnostic cannot replace this prefix.
        if a.pin==Q08_NUM:
            for other in (offline.RAW5,*sorted(Q08_SEALS-{Q08_NUM})):
                offline.rejected(lambda:collect.gather(interim,dict(identity,sealed=other)))
    return dict(group=group,experiment=a.experiment,ordinals=claim['selected'],authored_rows=len(rows),
                attempted_generations=sum(len(r['observations']) for r in rows),
                failures=sum(not r['solved'] for r in rows),open_claim_rejected=True)


def aggregate(root,split,collision,observer,fault):
    a=args(root,split,2)
    identity=collect.authorize(a,base_identity(a))
    outputs=[]
    # Only the unit-test assertion is persisted. Never publish indicative rates.
    summarize=bind(collect.summarize,write=lambda file,result:outputs.append(result))
    summarize(a,identity)
    report,=outputs
    pilot=split=='pilot'
    ok=split!=collision
    require(report['count']==report['regraded']==120 and not report['missing'] and
            report['statuses']==dict(solved=92,wrong=25,invalid=1,length=1,timeout=1) and
            report['invalid_tool_outputs']==1 and report['transport_errors']==int(not ok and fault=='read') and
            report['verified_timeouts']==int(ok) and
            report['unverified_timeouts']==int(not ok) and report['ordered_inputs'] and
            report['natural']['matched_cold'] and not report['timing_promotion'] and
            report['eligible_for_confirmation'] is (pilot and ok) and
            report['quality_gain'] is (not pilot and ok) and not report['promotion'],
            'wrong synthetic verdict or lost failure')
    for key,n in (('all',60),('coding',24),('tool',12)):
        score=report['natural']['solve'][key]
        require(score['draws']==10000 and score['tasks']==n,'wrong resampling unit')
    negatives=[]
    def reject(key,f):
        offline.rejected(f)
        negatives.append(key)

    def lost_last(*args,**kw):
        rows,head=observer(*args,**kw)
        return (rows[:-1],head) if rows[-1]['ordinal']==119 else (rows,head)
    with patch.object(collect,'prior',lost_last):
        reject('missing-119',lambda:collect.gather(a,identity))
    wrong=copy(a)
    wrong.resume=list(reversed(a.resume))
    reject('reversed-prefix',lambda:collect.gather(wrong,identity))
    wrong.resume=a.resume[:1]
    reject('omitted-second-arm',lambda:collect.gather(wrong,identity))
    slots,done,_=collect.gather(a,identity)
    # A second arm timeout before its matched cold boundary cannot be resumed.
    arm=copy(a)
    arm.overlay=slots[95][2]['arm']=='overlay'
    def prefix(stop):
        return {i:dict(done[i],first_in_process=i in (0,25,60,85)) for i in range(stop)}
    for stop,end in ((60,85),(85,120)):
        require([entry[0] for entry in collect.remaining(arm,slots,prefix(stop))]==list(range(stop,end)),
                'matched restart rejected')
    for stop in (84,86,95):
        try:
            collect.remaining(arm,slots,prefix(stop))
        except ValueError as error:
            require('second-arm startup mismatch' in str(error),'wrong matched-startup gate')
            negatives.append(f'second-arm-mismatch-{stop}')
        else:
            raise AssertionError('unmatched startup accepted')
    if pilot and ok:
        next_phase=args(root,'confirmation',0)
        swapped=offline.RAW5 if a.pin==Q08_NUM else Q08_NUM
        for key,overrides in (('cross-route',dict(route='router')),('cross-comparison',dict(experiment='T02')),
                              ('cross-seal',dict(sealed=swapped))):
            reject(key,lambda:collect.authorize(next_phase,{**identity,'split':'confirmation',**overrides}))
    if pilot and not ok:
        next_phase=args(root,'confirmation',0)
        reject('collision-cannot-open-confirmation',
               lambda:collect.authorize(next_phase,{**identity,'split':'confirmation'}))
    if a.pin==Q08_NUM:
        require(report['weights_scope']=='stock vs q08-full on separate launches','weight identity changed')
    return dict(split=split,experiment=a.experiment,authored_regrades=report['regraded'],
                challenge=fault if not ok else 'verified',verified_timeouts=report['verified_timeouts'],
                unverified_timeouts=report['unverified_timeouts'],
                authored_status_counts=report['statuses'],
                draws_per_group=10000,positive_lower_bound=report['natural']['solve']['all']['ci95'][0]>0,
                pilot_access_condition=report['eligible_for_confirmation'],
                confirmation_condition=report['quality_gain'],transport_errors=report['transport_errors'],
                timing_or_deployment_claim=False,rejected=negatives)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--phase',required=True,choices=(*NAMES,'pilot','confirmation'))
    p.add_argument('--collision',choices=('pilot','confirmation'))
    p.add_argument('--fault',choices=('read','token','prompt','finish','real','render','binding'),default='read')
    p.add_argument('--step',type=int,choices=(1,2),default=1)
    p.add_argument('--q08',action='store_true')
    a=p.parse_args()
    require(a.out.resolve().is_relative_to((BUCKET/'tools').resolve()) and a.out.is_dir()
            and not a.out.is_symlink() and not (a.collision and a.q08)
            and (a.out/'sentinel').read_text()==('q08' if a.q08 else a.collision or 'none')+'\n',
            'isolated non-creditable test directory required')
    journal,observer=model_observer(a.out)
    with patch.object(natural,'suite',challenges),patch.object(collect,'Inventory',journal),\
            patch.object(collect,'prior',observer),(a.out/(a.phase+'.log')).open('x') as out,redirect_stdout(out):
        result=(simulate(a.out,a.phase,a.collision,a.fault,a.step) if '-' in a.phase else
                aggregate(a.out,a.phase,a.collision,observer,a.fault))
    if '-' in a.phase:
        messages=(a.out/(a.phase+'.log')).read_text().splitlines()
        start=1 if a.phase.endswith('-A') else 61
        n=result['authored_rows']
        require(messages[:n]==[f'recorded {i} of 120' for i in range(start,start+n)] and
                not any(word in text for text in messages for word in ('solved','wrong','arm','sentinel-')),
                'live progress exposed a task outcome')
    result.update(status='PASS',scope=SCOPE,device_access=False,promotion=False,
                  model_measurements=0,real_confirmation_requests=0)
    write(a.out/(a.phase+'.json'),result)
    print(json.dumps(result))
