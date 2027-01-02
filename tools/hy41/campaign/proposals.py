# SPDX-License-Identifier: AGPL-3.0-only
"""Bind unmodified k4 proposal counters to the committed request that produced them."""
import hashlib
from functools import lru_cache
import re
import time
from compare import require

COPY=re.compile(r'MEASURED COPY entry 0 (\S+) case ([^ :]+): (\d+) of (\d+) rounds without a draft step, (\d+) of (\d+) copied tokens right')
SKIP=re.compile(r'MEASURED SKIP entry 0 (\S+) case ([^ :]+): draft steps with 1/2/3 slots computed: (\d+) (\d+) (\d+)')
DRAFT=re.compile(r'MEASURED DRAFT entry 0 case ([^ :]+): ([1-9]\d*) steps, us min .+')
LONG=re.compile(r'MEASURED DRAFT long step entry 0 case ([^ :]+) position (\d+): (\d+) us, host work beside it until (\d+), cards seen done at (\d+) (\d+) (\d+)')
ROWS=re.compile(r'ROWS entry 0 (\S+) case ([^ :]+): (\d+) new tokens in (\d+) passes, (\d+) drafts offered \(0 spoiled on purpose\), (\d+) taken, [0-9.]+ us per token')
SPEC=re.compile(r'MEASURED SPEC entry 0 (\S+) case ([^ :]+): (\d+) tokens in (\d+) rounds, \d+\.\d us per token = \d+\.\d tok/s; accepted (\d+\.\d{3}) of (\d+\.\d{3}) drafts a round; rounds with 1/2/3/4 rows: (\d+) (\d+) (\d+) (\d+); with 0/1/2/3 accepted: (\d+) (\d+) (\d+) (\d+)')

def parse(log):
    result={}
    pending=None
    fields={}
    receipt=[]
    for line in log.splitlines():
        if line.startswith(('HY41V2 BEGIN ','HY41 shutdown','engine ended','address check:')):
            require(not fields,'unclosed proposal receipt')
            pending=None
        if line.startswith('HY41V2 END '):
            m=re.match(r'HY41V2 END case=([^ ]+) ',line)
            require(m and not fields,'malformed native end')
            pending=m[1]
        if line.startswith(('ROWS entry','MEASURED SPEC entry','MEASURED DRAFT ','MEASURED SKIP')):
            require(pending,'receipt outside case')
            if line.startswith('ROWS'):
                m=ROWS.fullmatch(line)
                require(m and not fields and m[2]==pending,'invalid ROWS receipt')
                fields['arm']=m[1]
                fields['rows']=list(map(int,m.groups()[2:]))
            elif line.startswith('MEASURED SPEC'):
                m=SPEC.fullmatch(line)
                require(m and 'rows' in fields and 'spec' not in fields and 'slots' not in fields
                        and fields['arm']==m[1] and pending==m[2],'invalid SPEC receipt')
                rounds=fields['rows'][1]
                require(rounds>0 and (m[5],m[6])==tuple(
                    f'{fields["rows"][i]/rounds:.3f}' for i in (3,2)),'inconsistent SPEC averages')
                fields['spec']=list(map(int,m.groups()[2:4]+m.groups()[6:]))
            elif line.startswith('MEASURED DRAFT long step'):
                m=LONG.fullmatch(line)
                require(m and 'steps' in fields and 'slots' not in fields and pending==m[1],
                        'unbound native draft position')
                positions=fields['positions']
                require(int(m[2]) not in positions and len(positions)<min(5,fields['steps']),
                        'missing, duplicate or extra draft position')
                positions.append(int(m[2]))
            elif line.startswith('MEASURED DRAFT'):
                m=DRAFT.fullmatch(line)
                require(m and 'spec' in fields and 'steps' not in fields and 'slots' not in fields
                        and pending==m[1],'invalid draft step receipt')
                fields['steps']=int(m[2])
                fields['positions']=[]
            else:
                m=SKIP.fullmatch(line)
                require(m and 'spec' in fields and 'slots' not in fields and m[1]==fields['arm']
                        and m[2]==pending,'missing or invalid draft slots')
                fields['slots']=list(map(int,m.groups()[2:]))
                require(len(fields.get('positions',()))==min(5,fields.get('steps',0)),
                        'incomplete native draft positions')
            receipt.append(line)
            continue
        if not line.startswith('MEASURED COPY'):continue
        m=COPY.fullmatch(line)
        require(m and pending==m[2] and pending not in result and 'slots' in fields
                and fields['arm']==m[1],'misordered or invalid copy counters')
        skipped,rounds,taken,offered=map(int,m.groups()[2:])
        receipt.append(line)
        result[pending]=dict(**fields,case=pending,copy_rounds=skipped,rounds=rounds,
            copy_taken=taken,copy_offered=offered,sha256=hashlib.sha256('\n'.join(receipt).encode()).hexdigest())
        pending=None
        fields={}
        receipt=[]
    return result

def capture(client,key,t):
    # The native loop emits END on the pipe first, then flushes the ROWS/COPY
    # diagnostics before reading another command. Do not start a later turn
    # until that full line has arrived and is bound to this turn.
    if t['end']['count']<=1:return
    deadline=min(client.end,time.monotonic()+3)
    while True:
        raw=client.log.read_bytes()
        last=raw.rfind(b'\n')
        rows=parse(raw[:last+1].decode())
        if key in rows:
            require(list(rows)==[*client.frozen_copy,key],'unbound or reordered proposal counters')
            client.frozen_copy[key]=rows[key]
            return
        require(time.monotonic()<deadline,'missing complete native proposal counters')
        time.sleep(.01)

def feasible(widths,accepted,slots,copies,offered,taken):
    """Find one joint allocation of width and acceptance bins to copy and DFly.

    All histograms have a fixed number of bins, even for long continuations.
    Width index is offers (native rows minus one). The native k4 skip rule
    counts the failing confidence slot. One slot implies zero offers, two
    imply one, and three imply one to three after cache or length capping.
    """
    s1,s2,s3=slots
    w0,w1,w2,w3=widths
    a0,a1,a2,a3=accepted
    if w1+w2+w3!=copies+s2+s3 or w0<s1:
        return False
    # x3 determines the other two nonzero copy widths, via the copy count
    # and total offered. The two-slot steps must fit in the remaining w1.
    for x3 in range(max(0,offered-2*copies,(offered-copies-w2+1)//2),
                    min(w3,(offered-copies)//2,w1-s2-2*copies+offered)+1):
        x23=offered-copies-x3  # copies offering at least two
        # A sorted matching exists iff, at each i, accepts >= i fit in
        # offers >= i. Enforce this for BOTH sources. Let yi be copies
        # accepting at least i, so y1+y2+y3=taken. The y differences
        # cannot exceed the corresponding all-source acceptance bins.
        l1,h1=max(0,copies+w0-a0),min(copies,a1+a2+a3)
        l2,h2=max(0,a2+a3-(w2+w3-x23)),min(x23,a2+a3)
        l3,h3=max(0,a3-(w3-x3)),min(x3,a3)
        for y3 in range(l3,min(h3,taken//3)+1):
            rest=taken-y3
            lower=max(l2,y3,rest-h1,(rest-a1+1)//2)
            upper=min(h2,y3+a2,rest-l1,rest//2)
            if lower<=upper:
                return True
    return False

def copy_suffix(history,want):
    """Scalar suffix oracle matching hy41_copy_draft.hpp including overlapping copies."""
    for size in range(min(16,len(history)-1),4,-1):
        suffix=history[-size:]
        for start in range(len(history)-size-1,-1,-1):
            if history[start:start+size]==suffix:
                nxt=start+size
                period=len(history)-nxt
                return tuple(history[nxt+i%period] for i in range(want))
    return ()

def dfly_path(prompt,ids,counter):
    """Require a legal trajectory for the short, full-length DFly canary.

    The aggregate bins do not provide round order. Enumerate consistent
    schedules using the *mandatory* copy rule, current committed token,
    exact tail cap, and confidences implied by each SKIP bin. This only
    tests existence. No per-round timing or confidence is reconstructed.
    """
    require(len(prompt)==80 and len(ids)==64,'wrong positional DFly control')
    require(not {120000,120025}.intersection(ids),'unexpected HY41 stop in full-length DFly trajectory')
    seq=tuple(prompt)+tuple(ids)
    remaining=len(ids)-1
    mandatory={p-len(prompt) for p in counter['positions']}
    require(len(mandatory)==min(5,sum(counter['slots'])) and
            all(0<=at<remaining-1 for at in mandatory),'invalid DFly positions')
    # This control never crosses the 64/2048 regions. All positions fit
    # the native draft ring. No stop IDs are allowed by the fixed turn.
    copies=[]
    for at in range(remaining):
        cap=min(3,remaining-at-1)
        drafts=copy_suffix(seq[:len(prompt)+at+1],cap) if cap else ()
        hits=0
        while hits<len(drafts) and drafts[hits]==ids[at+hits+1]:
            hits+=1
        copies.append((cap,len(drafts),hits))
    def dec(bins,i):
        return bins[:i]+(bins[i]-1,)+bins[i+1:]
    visited=0
    @lru_cache(maxsize=60000)
    def possible(at,w,a,s,c,o,t):
        nonlocal visited
        visited+=1
        require(visited<=100000,'unresolved DFly attribution')
        if at==remaining:return not any(w+a+s+(c,o,t))
        if at>remaining or not feasible(w,a,s,c,o,t):return False
        cap,copied,hits=copies[at]
        # A recorded start must be visited, and cannot be a copy or a
        # no-draft tail. Never jump across it via an acceptance prefix.
        max_good=min((p-at-1 for p in mandatory if p>at),default=3)
        if copied:
            if at in mandatory or hits>max_good:return False
            return bool(c and o>=copied and t>=hits and w[copied] and a[hits]
                        and possible(at+hits+1,dec(w,copied),dec(a,hits),s,c-1,o-copied,t-hits))
        if not cap:
            return bool(w[0] and a[0] and possible(at+1,dec(w,0),dec(a,0),s,c,o,t))
        for step,offers in enumerate(((0,),(1,),(min(cap,2),cap))):
            if not s[step]:continue
            for offered in dict.fromkeys(offers):
                if not w[offered]:continue
                for good in range(min(offered,max_good),-1,-1):
                    if a[good] and possible(at+good+1,dec(w,offered),dec(a,good),dec(s,step),c,o,t):
                        return True
        return False
    spec=counter['spec']
    try:
        require(possible(0,tuple(spec[2:6]),tuple(spec[6:]),tuple(counter['slots']),
                         counter['copy_rounds'],counter['copy_offered'],counter['copy_taken']),
                'committed tokens cannot produce the reported copy and DFly trajectory')
    finally:
        possible.cache_clear()

def validate(t,tm,counter,arm,*,neural_required=False):
    end=t['end']
    require(all(type(tm[k]) is int and tm[k]>=0 for k in ('rounds','drafts_offered','drafts_taken')),
            'non-integral draft counters')
    rounds=tm['rounds']
    require(rounds+end['taken']==end['count']-1 and end['offered']==tm['drafts_offered']
            and end['taken']==tm['drafts_taken'],'inconsistent committed length or totals')
    if end['count']==1:
        require(counter is None and not end['offered'] and not neural_required,'invalid single commit')
        return
    require(counter and counter['arm']==arm and '@k4@' in arm and '@copy@' in arm,
            'missing or wrong proposal arm')
    skipped=counter['copy_rounds']
    copy_taken=counter['copy_taken']
    copy_offered=counter['copy_offered']
    offered=end['offered']-copy_offered
    accepted=end['taken']-copy_taken
    require(rounds==counter['rounds'] and rounds>0 and 0<=skipped<=rounds
            and skipped<=copy_offered<=3*skipped and 0<=copy_taken<=copy_offered
            and 0<=accepted<=offered<=3*(rounds-skipped),'impossible k4 proposal counters')
    slots=counter['slots']
    if counter.get('steps'):
        start=t['begin']['prompt']
        positions=counter['positions']
        require(len(set(positions))==len(positions)==min(5,counter['steps']) and
                all(start<=p<start+end['count']-1 and p<start+t['begin']['budget']-2
                    for p in positions),'invalid native draft step positions')
    weight=lambda counts:sum(i*v for i,v in enumerate(counts))
    require(len(slots)==3 and sum(slots)==counter.get('steps',0)<=rounds-skipped and
            slots[1]+slots[2]<=offered<=slots[1]+3*slots[2],'inconsistent draft-step histogram')
    require(counter['rows']==[end['count']-1,rounds,end['offered'],end['taken']],'ROWS disagreement')
    spec=counter['spec']
    widths,accepted_bins=spec[2:6],spec[6:]
    require(spec[:2]==[end['count']-1,rounds] and len(accepted_bins)==4
            and sum(widths)==sum(accepted_bins)==rounds and weight(widths)==end['offered']
            and weight(accepted_bins)==end['taken'] and all(
                sum(accepted_bins[i:])<=sum(widths[i:]) for i in range(1,4)),
            'inconsistent SPEC widths or acceptance histogram')
    require(feasible(widths,accepted_bins,slots,skipped,copy_offered,copy_taken),
            'no joint allocation of copy and DFly offers or accepts')
    if not t['begin']['drafts']:require(not end['offered'] and not sum(slots),'draft work on a raw turn')
    if neural_required:require(offered>0 and accepted>0,'no accepted DFly proposals')
    return dict(case=counter['case'],copy_offered=copy_offered,copy_taken=copy_taken,
                copy_rounds=skipped,model_offered=offered,model_taken=accepted,slots=slots)
