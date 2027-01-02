"""Steady, paced live traffic with distinct 256-token prompts. Not a peak benchmark."""
from warm import batch,body,out,cool,profile,vr,name,path,log,metrics
from pathlib import Path
import time,os,json,statistics,sys
modes=[(1,60),(2,60),(4,60),(4,300)]
def resident():
    for d in Path('/proc').glob('[0-9]*'):
        try:
            if d.joinpath('comm').read_text().strip()!='vj_m5n_engine':continue
            if 'm5n/fast/production' not in str(d.joinpath('exe').resolve()):continue
            return int(d.joinpath('status').read_text().split('VmRSS:')[1].split()[0])
        except OSError:pass
    raise RuntimeError('no live Fast process')
def prompt(j,i,c,period):
    x=(((j+1)*673+i*101+c*13+period*17)%13751)
    contexts=['earthquake records','outdoor air samples','rare book loans','delayed train departures']
    if (i+j)%3==0:
        return f'For scenario {x}, write an original 600-word mystery about a public employee discovering an anomaly in {contexts[i]}. Include three people with different motives, a surprising ending and lively dialogue. Give the story directly.'
    if (i+j)%3==1:
        return f'Implement a Python module for importing {contexts[i]} from CSV files into SQLite with transactional validation, batch size {x}, a CLI, several unit tests and inline documentation. Provide at least 70 lines of code. Begin with code.'
    return f'For test case {x}, write a guide of 600 words on designing a simple numerical alarm system for {contexts[i]}. Include an example using a median and interquartile range. Identify false alarms and work through two concrete scenarios.'
def soak(c,sec):
    label=f'soak-{c}-{sec}';cool()
    start=time.monotonic();wall=time.time();off=log.stat().st_size
    rates=[];ram=[];delays=[];run=0
    while time.monotonic()-start<sec:
        delay=cool();delays.append(delay)
        arm=time.monotonic();ram.append(resident())
        m,extra=batch(label+f'-{run}',[body(prompt(run,i,c,sec),256)for i in range(c)],0,wait=False)
        assert all(r['generated']==256 for r in m)
        assert len({r['lane'] for r in m})==c and all(r['chunk']==32 for r in m)
        assert max(r['sent_ns'] for r in m)<min(r['done_ns'] for r in m)
        rates.append(statistics.median(255000/r['decode_ms'] for r in m))
        run+=1
        # A fixed client arrival interval plus a check before each new cohort.
        rest=min([0,4.0,4.7,0,6.0][c]-(time.monotonic()-arm),sec-(time.monotonic()-start))
        if rest>0:time.sleep(rest)
    span=time.monotonic()-start
    text=log.read_bytes()[off:].decode(errors='replace')
    pauses=[s[:140] for s in text.splitlines() if 'pause' in s.lower() or 'cooling' in s.lower()]
    third=max(1,len(rates)//3)
    detail=dict(c=c,sec=sec,elapsed=span,start=wall,end=time.time(),cohorts=run,requests=run*c,tokens=run*c*256,
        rate=rates,first=statistics.median(rates[:third]),last=statistics.median(rates[-third:]),
        RSS_KiB=ram,preguard_s=delays,pauses=pauses)
    (path/(label+'-summary.json')).write_text(json.dumps(detail,indent=2))
    out('soak-results',c=c,seconds=round(span,2),rounds=run,guard_s=round(sum(delays),2),pauses=len(pauses),rss=[min(ram),max(ram),ram[-1]],first=round(detail['first'],2),last=round(detail['last'],2))
    assert span>=sec and not pauses
for pair in modes:
    if len(sys.argv)<4 or '-'.join(map(str,pair))in sys.argv[3:]:soak(*pair)
out('PASS',profile=profile)
