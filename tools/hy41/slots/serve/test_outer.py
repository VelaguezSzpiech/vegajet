#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Replay actual single-owner observer frames and adversarial mutations, offline only."""
from copy import deepcopy
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parents[1]/'campaign')]
import outer
import drain

errors=0
def reject(fn,*args):
    global errors
    try:fn(*args)
    except (ValueError,TypeError,KeyError,IndexError):
        errors+=1
    else:raise AssertionError('impossible observer status accepted')

def test(path):
    report=drain.strict_json((path/'live.json').read_bytes())
    raw=(path/'server.log').read_text()
    frames,final=outer.parse_hardware(raw)
    for suffix in ('\n',' ','RAS umc ue: 1\n','STRIPED_RELEASE count=36\n',
                   'GSESSION foreign\n','HY41 final {}\n','engine ended with 0\n'):
        reject(outer.parse_hardware,raw+suffix)
    job=json.JSONDecoder().raw_decode(raw)[0]['job']
    grant=dict(job=job['id'],grant=job,port=int(report['command'][6]),reserved=job['changed'],
               initial_ns=report['launch']['initial']['monotonic_ns'])
    info=outer.verify(grant,report,frames,final)
    assert info['observed']==report['telemetry_samples']
    for k in ('id','uid','mask','cards','created','power_cap','state','mclk_mhz','changed'):
        changed=deepcopy(grant)
        changed['grant'][k]=None
        reject(outer.verify,changed,report,frames,final)
    for k in ('job','port','reserved','initial_ns'):
        reject(outer.verify,dict(grant,**{k:0}),report,frames,final)
    for k in ('loads','wait','max_sec','campaign','purpose','op','state','changed'):
        entry=dict(report['ledger_row'],**{k:None})
        reject(outer.verify,grant,dict(report,ledger_row=entry),frames,final)
    for nth in (0,1,-1):
        for k,v in (('error','busy'),('epoch',0.0),('monotonic_ns',1)):
            altered=frames.copy()
            altered[nth]=dict(frames[nth],**{k:v})
            reject(outer.verify,grant,report,altered,final)
        for k,v in (('watts',True),('watts',201.),('uid',''),('sclk',0),('mclk',False),
                    ('mem_mC',72000),('junction_mC',81000),('errors',{}),('error','unknown')):
            altered=frames.copy()
            altered[nth]=deepcopy(frames[nth])
            altered[nth]['cards'][2][k]=v
            reject(outer.verify,grant,report,altered,final)
    for key in ('ce','de','ue'):
        altered=deepcopy(final)
        altered['cards'][0]['errors']['umc'][key]+=1
        reject(outer.verify,grant,report,frames,altered)
    altered=frames.copy()
    altered[2]=dict(altered[2],monotonic_ns=altered[1]['monotonic_ns']+1_000_000)
    reject(outer.verify,grant,report,altered,final)
    reject(outer.verify,grant,report,frames,dict(final,error='fault'))
    reject(outer.verify,grant,report,frames[:-1],final)
    for sep in ('\x00','\r','\v','\x85','\u2028'):
        reject(outer.parse_hardware,raw.replace('\nHY41 hardware ',sep+'HY41 hardware ',1))
    print(path.name,info['observed'],info['maximum_gap_ns'])

if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    base=Path(sys.argv[1])
    for name in ('serialfour1a','num7r-diag-direct-04','num7r-diag-router-02','code8b0r1'):
        test(base/name)
    print('PASS historical RAS and grant checks,',errors,'mutations rejected')
