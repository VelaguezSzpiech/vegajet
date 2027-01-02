#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Challenge every evidence boundary without altering measured data."""
import copy
from pathlib import Path
import sys
import paired_clock as clock
from paired_clock import MIN, PERIOD, require, attest, strict_json

def main(root):
    count=0
    def reject(f,*args):
        nonlocal count
        try:f(*args)
        except (ValueError,TypeError,KeyError,IndexError):
            count+=1
            return
        raise AssertionError('impossible paired schedule accepted')
    for n in ('g7r-probe1','raw64r1'):
        result=clock.regrade(root,n)
        p=root/n
        obj=strict_json((p/'live.json').read_bytes())
        log=(p/'server.log').read_bytes()
        _,m=attest.CHANNEL.finditer(log)
        channel=log[m.end():m.end()+int(m[3])]
        launch=obj['child_launch']
        rows,spans,paused=clock.parse(channel,launch)
        require(not paused and len(spans)==int(n=='raw64r1'),'fixture mismatch')
        for i in (0,1,len(rows)//2,len(rows)-1):
            t=rows[i][0]
            for dt in (-1,0,1,MIN-1,500000001):
                revised=rows.copy()
                revised[i]=(t,t+dt,*rows[i][2:])
                reject(clock.cadence,revised,launch)
            for dt in (MIN,MIN+1):
                revised=rows.copy()
                revised[i]=(t,t+dt,*rows[i][2:])
                clock.cadence(revised,launch)
        for tag in (b'HY41CHILD ',b'HY41PULSE ',b'peak HBM,',b'watcher trip '):
            for bad in (b' ',b'\r',b'\x0b',b'\n',tag,b'0',b''):
                reject(clock.parse,channel.replace(tag,bad+(tag if bad else b''),1),launch)
        if spans:
            for tag in (b'thermal pause ',b'thermal resume '):
                for bad in (b'thermal',b'thermal pause 0',b'',b'\n'):
                    reject(clock.parse,channel.replace(tag,bad,1),launch)
            (a,b,c,d),=spans
            assert a<b<c<d
            assert clock.bounds(spans,a,b)==[0,b-a] and clock.bounds(spans,b,c)==[c-b,c-b]
            assert clock.bounds(spans,d,d+1)==[0,0]
            assert result['request_coverage_ns'][0]==[0,0]
            assert result['request_coverage_ns'][1]==[c-b,d-a]
        start=obj['client_started_ns']
        sample=clock.admission_frame((p/'ready.frame').read_bytes())
        for dt in (-1,0,1,MIN-1,750000001):
            reject(clock.verify_prefill,sample+dt,sample+dt,(p/'ready.frame').read_bytes())
        for dt in (MIN,MIN+1,750000000):
            clock.verify_prefill(sample+dt,sample+dt,(p/'ready.frame').read_bytes())
        print(n,len(rows),'paired pulses',len(spans),'pause periods')
    # Artificial monotonic schedule. Poll-loop time starts before the
    # actual sample, and may be earlier than t by any interlock overhead.
    first=10**9
    admitted=first+MIN+200_000_000
    after=admitted+MIN+1
    launch=dict(sample_ns=admitted,before_ns=after-1,after_ns=after,sequence=1)
    rows=[(first,first+MIN),(admitted,admitted+MIN)]
    rows.extend((after+i*PERIOD,after+i*PERIOD+MIN) for i in range(10))
    clock.cadence(rows,launch)
    for i in range(2,len(rows)):
        revised=rows.copy()
        revised[i]=tuple(x-1 for x in rows[i])
        reject(clock.cadence,revised,launch)
        revised[i]=tuple(x+50_000_000 for x in rows[i])
        clock.cadence(revised,launch)
    reject(clock.cadence,[(first,first+MIN+1),*rows[1:]],launch)
    print('PASS',count,'paired observer, channel, cadence and thermal counterexamples rejected')

if __name__=='__main__':main(Path(sys.argv[1]))
