# SPDX-License-Identifier: AGPL-3.0-only
"""Bind a live supervisor's physical RAS stream and both broker grants."""
import json
import re
from drain import strict_json
import telemetry
from ledger import exact, need

NS=1_000_000_000

def parse_hardware(log):
    """Only native LF records can delimit a sample, including the last one."""
    need(type(log) is str and log.endswith('\n') and
         re.search(r'[\0\r\v\f\x1c-\x1e\x85\u2028\u2029]',log) is None,
         'invalid foreground framing')
    markers=('HY41 hardware ', 'HY41 final ')
    frames=[]
    final=None
    for line in log[:-1].split('\n'):
        need(final is None,'bytes after final hardware sample')
        if not any(k in line for k in markers):
            continue
        need(final is None and line.startswith(markers),'misplaced observer record')
        body=line.split(' ',2)[2]
        frame=strict_json(body)
        need(body==json.dumps(frame,allow_nan=False),'uncanonical physical sample')
        if line.startswith(markers[1]):final=frame
        else:frames.append(frame)
    need(frames and final is not None, 'incomplete physical observation')
    return frames,final

def verify(grant,r,frames,final):
    """The first and last samples need not be a second from their neighbors.

    In the monitoring loop p.wait(timeout=1) must time out before another
    interior sample. The live route does not use card.sh's direct-mode sleep.
    """
    live=grant['grant']
    row=r['ledger_row']
    need(ledger_fields(live,row) and grant['job']==live['id']==r['job']==r['launch']['job'] and
         grant['reserved']==live['changed'] and type(grant['port']) is int and
         str(grant['port'])==r['command'][6]==r['launch']['command'][8],
         'private process and drained job differ')
    initial=r['launch']['initial']
    series=[initial,*frames,final]
    need(len(series)==r['telemetry_samples'] and len(series)>2,'missing outer samples')
    counters=None
    times=[]
    for frame in series:
        need(type(frame) is dict and set(frame)=={'cards','epoch','monotonic_ns'} and
             type(frame['epoch']) is float and 0<frame['epoch']<2**35 and
             type(frame['monotonic_ns']) is int and frame['monotonic_ns']>0 and
             telemetry.clean(frame),'unsuccessful outer RAS reading')
        for c in frame['cards']:
            need(set(c)=={'errors','sclk','mclk','watts','mem_mC','junction_mC','uid'} and
                 all(type(c[k]) is int and c[k]>0 for k in ('sclk','mclk','mem_mC','junction_mC'))
                 and c['mem_mC']<72000 and c['junction_mC']<81000 and
                 type(c['watts']) is float and 0<c['watts']<=200,'wrong private hardware reading')
        errors=[c['errors'] for c in frame['cards']]
        if counters is None:counters=errors
        need(exact(counters,errors),'changed RAS reading')
        times.append(frame['monotonic_ns'])
    gaps=[b-a for a,b in zip(times,times[1:])]
    need(all(0<x<=3*NS for x in gaps) and all(x>=NS for x in gaps[1:-1]) and
         exact(max(gaps)/NS,r['observer_max_gap_seconds']),'impossible observer cadence')
    need(exact([times[0],times[-1]],r['hardware_interval_ns']) and
         r['submitted_ns']<=grant['initial_ns']==times[0]<r['child_launch']['before_ns']
         <r['collection_interval_ns'][0]<r['collection_interval_ns'][1]<=times[-1],
         'outer and supervised child timelines differ')
    need(row['created']<=live['changed']<=initial['epoch']<=final['epoch']<row['changed']+1 and
         live['changed']-row['created']<=row['wait']+1 and
         row['changed']-live['changed']<=row['max_sec']+1,
         'grant window does not cover the observed child')
    return dict(observed=len(times),first_ns=times[0],last_ns=times[-1],
                minimum_interior_gap_ns=min(gaps[1:-1],default=None),maximum_gap_ns=max(gaps))

def ledger_fields(grant,row):
    keys=('id','uid','mask','cards','created','power_cap')
    return (type(row) is dict and type(grant) is dict and
            all(k in grant and k in row and exact(row[k],grant[k]) for k in keys)
            and grant['state']=='reserved' and grant['mclk_mhz']==1140
            and type(grant['changed']) is int and type(row.get('changed')) is int
            and row['state']=='drained' and row['purpose']=='hy41-live' and row['op']=='run'
            and exact(row.get('loads'),1) and exact(row.get('wait'),30) and
            type(row.get('max_sec')) is int and row['max_sec']>0 and
            row.get('campaign') is (row['max_sec']>1800))
