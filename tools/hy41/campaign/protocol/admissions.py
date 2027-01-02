# SPDX-License-Identifier: AGPL-3.0-only
"""Bind secondary admission decisions to the enclosing request and native producer."""
import re
from compare import require

ROUTER=re.compile(rb'HY41_ROUTER ([1-9]\d{0,19}) ([1-9]\d?) ([1-9]\d?) ([1-9]\d{0,2}) 0 ([1-9]\d{0,19})\n')


def observed(frame,stamp):
    require(type(stamp) is int and isinstance(frame,list) and len(frame)==5
            and all(type(v) is int for v in frame) and 0<frame[0]<72 and 0<frame[1]<81
            and 0<frame[2]<126 and frame[3]==0 and frame[4]>0 and 0<=stamp-frame[4]<=750_000_000,
            'invalid secondary admission')
    return dict(observed_ns=stamp,temperature=frame)


def router_log(folder):
    with (folder/'router.log').open('rb') as stream:
        last=0
        for line in stream:
            match=ROUTER.fullmatch(line)
            require(match is not None,'non-numeric, malformed or partial attachment receipt')
            when,h,j,v,t=map(int,match.groups())
            require(when>last,'non-monotone attachment decisions')
            last=when
            yield observed([h,j,v,0,t],when)


def bind(folder,report,route,log, *, complete=True):
    """Cover every client check, physical dispatch and HTTP 400 decline.

    Concurrent requests can reach the router in any order. Match decisions to
    intervals by earliest deadline, requiring a one-to-one assignment.
    """
    import attest
    reads=iter(router_log(folder)) if route in ('router','both') else iter(())
    extra=[]
    last=0
    for attempt in report['attempts']:
        where=attempt.get('route',route)
        require(where in ('direct','router') and route in ('both',where),'inconsistent dispatch path')
        start=round(attempt['start']*1e9)
        end=round((attempt['start']+attempt['wall'])*1e9)
        mark=attempt['temperature'][4]
        require(last<=mark and 0<=start-mark<=750_000_000 and start<end,'non-monotone launch frames')
        last=mark
        if 'session_admission' in attempt:
            cooled=attempt.get('observed_ns')
            require(type(cooled) is int and mark<=cooled<=start,'missing or late primary observation')
            entry=attempt['session_admission']
            stamp=entry['observed_ns']
            temp=entry['temperature']
            require(start<=stamp<=end and last<=temp[4] and entry==observed(temp,stamp),
                    'client health outside attempt')
            extra.append(entry)
            last=temp[4]
        if where=='router':
            intervals=attempt.get('intervals',[[start,end]])
            require(intervals and all(type(x) is int and type(y) is int
                    and start-1<=x<y<=end+1 for x,y in intervals),'invalid dispatched interval')
            pending=list(intervals)
            while pending:
                hit=next(reads,None)
                require(hit is not None,'missing attached admission')
                stamp=hit['observed_ns']
                active=[span for span in pending if span[0]<=stamp<=span[1]]
                require(active and hit['temperature'][4]>=last,'attached decision outside request')
                pending.remove(min(active,key=lambda span:span[1]))
                extra.append(hit)
                last=hit['temperature'][4]
    require(next(reads,None) is None,'unaccounted router decisions')
    if complete:
        require(report.get('stage')=='protocol' and 'guard_sha256' in report,
                'missing supervised protocol guard identity')
        if report['guard_sha256'] in (attest.PULSE_GUARD,*attest.TIMED_GUARDS):
            # Reuse the producer parser, sequence and hysteresis checks. Each
            # extra frame must be an identical producer tuple at its timestamp.
            audit=dict(report,attempts=[*report['attempts'],*extra])
            attest.pulses(audit,log)
            require(audit['pulses']==report['pulses'],'independent pulse replay mismatch')
            published={int(m[2]):int(m[3]) for line in log.splitlines()
                       if (m:=attest.PULSE.fullmatch(line))}
            for entry in audit['attempts']:
                observed_ns=(entry['observed_ns'] if 'observed_ns' in entry else
                             round(entry['start']*1e9))
                require(published[entry['temperature'][4]]<=observed_ns,
                        'admission precedes producer publication')
            if report['guard_sha256'] in attest.TIMED_GUARDS:
                require(audit['child_launch']==report['child_launch'],'different timed launch event')
    return len(extra)
