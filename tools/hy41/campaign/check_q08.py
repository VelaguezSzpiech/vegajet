#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Q08 QA-only releases, command capture, handler and attached route controls. CPU only."""
import argparse
from contextlib import redirect_stdout
from copy import copy
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent/'tasks'))
import offline
import check_commands as cmds
import check_routes
import wiretest
from common import (BUCKET, Q08_NUM, RAW5, canonical, identities, live, require, reviewed, sha,
                    strict_json, weight_kind, weight_scope, write)
from capture import records, weights
from pack_identity import checked
from transcript import Q08_SEALS
import diagnostic
import natural


def reject_cross_arm(root):
    read=lambda arm,route:strict_json((root/(arm+'-'+route)/'live.json').read_bytes())
    fixed=read('stock','direct')
    alternate=read('full','router')
    for arm in ('stock','full'):
        left=read(arm,'direct')
        right=read(arm,'router')
        check_routes.same_weights(Q08_NUM,arm=='stock',left,right)
        offline.rejected(lambda:check_routes.same_weights(Q08_NUM,arm=='stock',fixed,alternate))
        offline.rejected(lambda:check_routes.same_weights(Q08_NUM,arm=='stock',left,dict(right,pack=RAW5)))
        # A structural diagnostic has no quality plan and no task credit.
        offline.rejected(lambda:cmds.collect.prior(root/(arm+'-router'),dict(sealed=Q08_NUM),{},offline=True))
    return 6


def arguments(folder):
    archive=reviewed(Q08_NUM)['archive']
    build=archive/'build/engines/hy41'
    a=offline.options(folder,'Q08',count=60,blocks=1,quality_only=True,pin=Q08_NUM)
    obtain=lambda v:identities(build,archive/'assets.json',v)
    identity=obtain(a)
    for pin in sorted(Q08_SEALS-{Q08_NUM}):
        offline.rejected(lambda:reviewed(pin))
        offline.rejected(lambda:checked(pin,archive,quality='Q08'))
    rejects=[]
    def reject(key,action):
        offline.rejected(action)
        rejects.append(key)
    reject('t03',lambda:checked(Q08_NUM,archive))
    reject('archived-t03',lambda:checked(Q08_NUM,archive,archived=True))
    reject('marked',lambda:checked(Q08_NUM,archive,quality='Q08',marked=True))
    reject('T01',lambda:checked(Q08_NUM,archive,quality='T01'))
    require(checked(Q08_NUM,archive,quality='Q08')['runtime']==identity['identities']['runtime'],
            'different runtime')
    count=cmds.manifest(archive/'live.sha256',Q08_NUM,[])
    for key,overrides in (
            ('timed',dict(quality_only=False)),('T04',dict(experiment='T04')),
            ('standalone',dict(experiment='standalone')),('cold',dict(cold=True)),
            ('timed-blocks',dict(blocks=5)),('diagnostic-mixed',dict(q08_diagnostic=True))):
        x=copy(a)
        vars(x).update(overrides)
        reject(key,lambda:obtain(x))
    old=offline.options(folder,'Q08')
    former=identities(offline.BUILD,BUCKET/'assets.json',old)
    require(weight_scope(identity)!=weight_scope(former) and
            identity['identities']['overlay']!=former['identities']['overlay'] and
            all(identity['identities'][k]==former['identities'][k] for k in
                ('tokenizer','template','settings','pack','engram','draft')),'incorrect QA branch')
    for ref,kind in ((identity,'q08-full'),(former,'hybrid-first-plane')):
        good='\n'.join(x.decode() for x in live.attest.OVERLAYS[kind])
        weights(good,ref,True)
        weights('stock baseline',ref,False)
        reject(kind+'-other',lambda:weights(good,former if ref==identity else identity,True))
        reject(kind+'-stock',lambda:weights(good,ref,False))
        reject(kind+'-partial',lambda:weights(good[:-1],ref,True))
        reject(kind+'-absent',lambda:weights('',ref,True))
        reject(kind+'-conflicting',lambda:weights(good+'\nOVERLAY',ref,True))
        reject(kind+'-doubled',lambda:weights(good+'\n'+good,ref,True))
    cmds_list=[]
    for arm in ('stock','full'):
        for route in ('direct','router'):
            opts=['--seconds','900','--q08',arm,'--start','0','--count','8']
            name='q08-check-'+arm+'-'+route
            cmds_list.append(cmds.invocation(diagnostic,Q08_NUM,route,opts,name,overlay=arm=='full'))
    for arm,pin in ((None,Q08_NUM),('full',RAW5),('stock',RAW5)):
        x=offline.options(folder,pin=pin,q08=arm)
        reject('bad-diagnostic-'+str(arm),lambda:diagnostic.select_weights(x))
    roster={i:(i,c,s) for i,c,s in natural.roster('Q08','pilot')}
    stock=natural.select(a,roster,{})
    done={i:dict(first_in_process=j==0) for j,(i,_,_) in enumerate(stock)}
    reject('second-stock',lambda:natural.select(a,roster,done))
    a.overlay=True
    require(canonical(obtain(a))==canonical(identity),'arms do not share comparison identity')
    reject('first-full',lambda:natural.select(a,roster,{}))
    candidate=natural.select(a,roster,done)
    require(len(stock)==len(candidate)==60 and
            all(s['arm']=='stock' and c['arm']=='overlay' and s['id']==c['id'] and
                s['cold'] is c['cold'] is (i==0)
                for i,((_,_,s),(_,_,c)) in enumerate(zip(stock,candidate,strict=True))),
            'unmatched QA arm order')
    return dict(arm=Q08_NUM,layout=identity['overlay_layout'],former=former['overlay_layout'],
                labels=[weight_scope(identity),weight_scope(former)],bound_files=count,requests=cmds_list,
                rejected=rejects,paired_ids=len(stock))


def loopback(folder,renderer,route,arm):
    archive=reviewed(Q08_NUM)['archive']
    build=archive/'build/engines/hy41'
    out=folder/(arm+'-'+route)
    a=offline.options(out,seconds=900,stage='protocol',route=route,count=8,blocks=1,pin=Q08_NUM,q08=arm)
    diagnostic.select_weights(a)
    identity=identities(build,archive/'assets.json',a)
    out.mkdir(mode=0o700)
    original=wiretest.http.handler
    def handler(*args):
        result=original(*args)
        result.do_GET.__globals__['a'].stock=not a.overlay
        return result
    with patch.object(wiretest.http,'handler',handler),\
            wiretest.http.fixture(a,renderer,build/'hy41_serve.py') as (c,data):
        data['launch']['host']=identity['identities']['build']
        command=data['launch']['command']
        if a.overlay:
            command.remove('--stock')
        command.extend(['--trace-committed','1','--reset-far-padding'])
        require(data['scope']=='OFFLINE FIXTURE' and data['health']['weights']==
                ('uncensored' if a.overlay else 'stock'),'wrong test adapter')
        live.clean_health(data['health'],a)
        (out/'ready.json').write_bytes(canonical(data))
        c.bind('ready.json')
        c.report.update(launch=data['launch'],scope='SYNTHETIC CPU ONLY')
        source=wiretest.Reply(c,renderer)
        c.engine.ask=source.ask
        job=diagnostic.Diagnostic(c,build/'tokenizer.json',offline=True,identity=identity)
        job.run(source.diagnostic,wiretest.PROFILES)
        plan=strict_json((out/'diagnostic-plan.json').read_bytes())
        require(plan==diagnostic.plan_for(a,0,8,True) and plan['weights']==weight_kind(Q08_NUM,not a.overlay)
                and plan['scope']=='fixture','missing synthetic label')
        log=c.log.read_text()
        if a.overlay:
            offline.rejected(lambda:c.final_check(log))
            # The observer gate independently verifies the loader and hashes.
            # These synthetic lines are local to the CPU fixture.
            log+='\n'.join(x.decode() for x in live.attest.OVERLAYS['q08-full'])+'\n'
            c.log.write_text(log)
        require(c.final_check(log)==source.writer.serial==8 and not source.script,'missing response')
        rows=[strict_json(raw) for raw in (out/'diagnostic.jsonl').read_bytes().splitlines()]
        require(len(rows)==8 and all(r['solved'] for r in rows) and sum(r['calls'] for r in rows)==2,
                'authored diagnostic reply failed')
        c.report.update(drained=False,status='FIXTURE',native_count=8,receipt_sha256=c.frozen_files,
                        evidence_sha256={p.name:sha(p) for p in out.iterdir() if p.is_file()})
        write(out/'live.json',c.report)
        return check_routes.commitments(rows,list(records(log,job.arm)),route)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--no-loopback',action='store_true')
    a=p.parse_args()
    require(a.out.resolve().is_relative_to((BUCKET/'tools').resolve()) and not a.out.exists(),
            'new private CPU control path required')
    a.out.mkdir(mode=0o700)
    checks=arguments(a.out)
    write(a.out/'arguments.json',checks)
    routes=[]
    if not a.no_loopback:
        renderer=wiretest.http.Renderer(reviewed(Q08_NUM)['archive']/'build/engines/hy41')
        with (a.out/'fixture.log').open('x') as out,redirect_stdout(out):
            for arm in ('stock','full'):
                sides=[loopback(a.out,renderer,route,arm) for route in ('direct','router')]
                require(check_routes.pair(*sides,0,8)['exact'],'different route results')
                routes.append(dict(arm=arm,pairs=8,authored_tool_pairs=2))
    report=dict(status='PASS',scope='scripted CPU diagnostic and gate checks only',
                device_access=False,model_measurements=0,task_credit=False,promotion=False,
                mixed_route_negatives=reject_cross_arm(a.out) if routes else 0,
                arguments_sha256=sha(a.out/'arguments.json'),negatives=len(checks['rejected']),
                matched=checks['paired_ids'],diagnostic_commands=len(checks['requests']),routes=routes)
    write(a.out/'summary.json',report)
    print(json.dumps(report))
