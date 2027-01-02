#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Test selector, command and receipt bindings without launching any process."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
import slot_policy as p

BASE = Path('/srv/dev-bulk/builds/hy41/cert-1229-1229')
count = 0

def reject(f, *args):
    global count
    try:
        f(*args)
    except (ValueError, KeyError, TypeError):
        count += 1
        return
    raise AssertionError('invalid selector or receipt accepted')

def test(w):
    a=SimpleNamespace(pin=p.PIN,slot_width=w,overlay=False,ctx=262144,reset=True,
                      prefix_ram=False,stage='protocol',trace=2,seconds=450)
    for name in ('sealed-tag-a4','sealed-tag-b4'):
        p.inventory(a,BASE/'slots/serve'/name)
    for name in ('sealed-tag-a3','sealed-tag-b3','sealed-tag-a2'):
        reject(p.inventory,a,BASE/'slots/serve'/name)
    for k,bad in {
        'pin':[None,'0'*64], 'slot_width':[True,False,None,1,3,5,'2',float(w)],
        'overlay':[True,0], 'ctx':[262144.0,1048576,524288], 'reset':[False,1],
        'prefix_ram':[True,0], 'g_replay':[True,0], 'process':['serial'], 'hy41_decode':['D01'],
        'stage':['serial','raw8'], 'trace':[True,1,None,2.0],
    }.items():
        for v in bad:
            b=deepcopy(a)
            setattr(b,k,v)
            reject(p.width_of,b)
    health=dict(status='ok',model='hy4.1-flash',waiting=0,context=262144,active_slots=w,
                weights='stock',target_only=True,inflight=0,parked_slots=0)
    p.health(health,w)
    reject(p.health,health,1)
    for k,v in health.items():
        bad=dict(health)
        del bad[k]
        reject(p.health,bad,w)
        for q in (None, float(v) if type(v) is int else 1):
            reject(p.health,dict(health,**{k:q}),w)
    prior=json.loads((BASE/'serialfour1a/live.json').read_text())
    plan=json.loads((BASE/'serialfour1a/plan.json').read_text())
    port=int(prior['command'][6])
    old=SimpleNamespace(pin=prior['pack'])
    p.check_launch(old,prior,plan,port)
    p.health(json.loads((BASE/'serialfour1a/ready.json').read_text())['health'],1)
    reject(p.check_launch,a,prior,plan,port)
    # Derive a virtual launch in memory from the real serial shape. No
    # virtual grant, process, hardware sample or receipt is published.
    for obj in (plan,prior):
        obj['slot_width']=w
        obj['weight_kind']='stock'
        obj['pack']=p.PIN
        obj['stage']='protocol'
        obj['command'][2]=str(a.seconds)
        obj['command']+=['--slot-width',str(w)]
    prior['launch']['command'][11:11]=['--chats',str(w),'--slot-width',str(w)]
    prior['launch']['host']=p.HOST
    p.check_launch(a,prior,plan,port)
    reject(p.check_launch,old,prior,plan,port)
    for obj in (plan,prior,prior['launch']):
        for k in ('pack','slot_width','host','trace','context','reset','stock','job','weight_kind'):
            if k not in obj:continue
            v=obj[k]
            obj[k]=None
            reject(p.check_launch,a,prior,plan,port)
            obj[k]=v
        args=obj['command']
        for j in range(len(args)):
            if obj is prior['launch'] and j==6:
                # Model name and location are checked against assets.json by transcript.snapshot.
                continue
            obj['command']=args[:j]+args[j+1:]
            reject(p.check_launch,a,prior,plan,port)
        for flag in ('--slot-width','--chats','--hy41-decode','--prefix-ram','--overlay','--stock'):
            obj['command']=args+[flag,'2']
            reject(p.check_launch,a,prior,plan,port)
        obj['command']=args

if __name__=='__main__':
    for w in (2,4):test(w)
    print('PASS CPU dual private widths, real archived serial,',count,'selector/command faults')
