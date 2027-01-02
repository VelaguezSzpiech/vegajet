#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Replay retained thermal records and invalidate incomplete supervised runs on CPU."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import sys
import live
from live import attest, require, sha

sys.path.insert(0,str(live.HERE.parent/'thermal'))
import pulse

def main(root):
    require(hashlib.sha256(pulse.guard()).hexdigest()==attest.PULSE_GUARD,'unreviewed publisher')
    n=0
    def denied(f,*args):
        nonlocal n
        try:f(*args)
        except ValueError:
            n+=1
            return
        raise AssertionError('unsafe evidence credited')
    t=10**10
    rows=[
        [0,t,t+1000,51,60,106,0],
        [1,t+150000000,t+250000000,60,73,122,1],
        [2,t+300000000,t+300000001,65,68,116,1],
        [3,t+450000000,t+450000001,64,73,116,1],
        [4,t+600000000,t+600000001,64,72,117,1],
        [5,t+750000000,t+750000001,64,72,116,0],
        [6,t+1000000000,t+1500000000,54,60,112,0]]
    r=dict(hardware_interval_ns=[t-1,t+2*10**9],peaks=[65,73,122],guard_sha256=attest.PULSE_GUARD,
           ready_monotonic_ns=t,ready_temperature=[51,60,106,0,t],
           attempts=[dict(temperature=[64,72,116,0,t+750000000])])
    dump=lambda data:'\n'.join('HY41PULSE '+' '.join(map(str,row)) for row in data)
    log=dump(rows)
    out=deepcopy(r)
    attest.pulses(out,log)
    for k,bad in ((3,57),(5,117)):
        # A later cool pulse is insufficient. Neither mutation reaches
        # the pause threshold, alters the peaks or breaks health membership.
        high=deepcopy(rows)
        high[0][k]=bad
        denied(attest.pulses,dict(r,ready_temperature=[*high[0][3:],t]),dump(high))
    peak='peak HBM, junction, VrMem1 raw [65, 73, 122]\n'
    attest.pulses(dict(r,launch={}),log+'\n'+peak)
    denied(attest.pulses,dict(r,launch={}),dump(rows[:-1])+'\n'+peak+dump(rows[-1:]))
    require(out['pulses']==dict(count=7,max_publication_ns=500000000,
          max_coverage_ns=750000000,pause_frames=4,first=t,last=t+1000000000),'boundary evidence')
    for s in ['',log.replace('HY41PULSE 2','HY41PULSE 02'),log.replace('HY41PULSE 5','HY41PULSE 6'),
              log+'\nHY41PULSE_FAILURE cause=stale',log+'\n'+log,dump(rows[:2]+rows[3:])]:
        denied(attest.pulses,deepcopy(r),s)
    for i,k,v in [(0,1,t-2),(1,1,t),(4,2,t),(6,2,t+1500000001),(6,1,t+999999999),
                  (2,3,72),(2,4,81),(2,5,126),(3,3,0),(3,4,0),(3,5,0),(4,6,2)]:
        data=deepcopy(rows)
        data[i][k]=v
        denied(attest.pulses,deepcopy(r),dump(data))
    for j in range(len(rows)):
        data=deepcopy(rows)
        data[j][6]^=1
        denied(attest.pulses,deepcopy(r),dump(data))
    for k,v in [('peaks',[65,73,123]),('ready_monotonic_ns',t+1),
                ('ready_temperature',[51,60,106,False,t]),('guard_sha256',pulse.GUARD),
                ('attempts',[dict(temperature=[64,72,115,0,t+750000000])]),
                ('attempts',[dict(temperature=[64,72,116,0,t+750000001])])]:
        denied(attest.pulses,dict(r,**{k:v}),log)
    for name in ['afterpower1','n5stock','n8stock','n5over']:
        path=root/name
        r=json.loads((path/'live.json').read_bytes())
        raw=(path/'server.log').read_text()
        require(sha(path/'server.log')==r['server_sha256'],'changed server evidence')
        if name in ('afterpower1','n5stock'):require(r['evidence_sha256'],'no evidence seals')
        for key,digest in r.get('evidence_sha256',{}).items():
            require(sha(path/key)==digest,'changed evidence '+key)
        if name=='n5over':
            require(r['status']=='INCOMPLETE','failed run credited')
            denied(attest.telemetry,r,raw)
            continue
        temperature=json.loads((path/'ready.json').read_text())['health']['temperature']
        r.update(ready_temperature=temperature,ready_monotonic_ns=temperature[4],guard_sha256=pulse.GUARD)
        attest.telemetry(r,raw)
        print('retained',name,r['telemetry_samples'],r['peaks'],'legacy guard')
        denied(attest.telemetry,dict(r,guard_sha256=attest.PULSE_GUARD),raw)
        denied(attest.telemetry,dict(r,ready_monotonic_ns=r['hardware_interval_ns'][1]+1),raw)
    print('PASS',n,'negative controls, exact health samples, 500/750 ms bounds and legacy receipts')

if __name__=='__main__':main(Path(sys.argv[1]))
