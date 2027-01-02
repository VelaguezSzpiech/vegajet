#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Reconstruct registered CPU comparisons from individual arms and independent prefix arithmetic."""
import argparse
from array import array
from collections import Counter, OrderedDict, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
import sys
from replay import ROOT, references, sources, commitments, check, sha, strict_json
from rolling import Prefix

REGISTERED='16ef3b5aee640c8b68e658f5d99c33bc227635f6247dbb0414bbba970e19ce28'
PAIRS=(('base','system'),('system','history'),('base','history'))
TIMES=('encode_ns','total_ns','cpu_ns')


def canonical(data):
    return json.dumps(data,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':'))


def expected(table,tools,tok,chat):
    # Reconstruct each retained prefix and peak in isolation. No calls to
    # either cache, ticket issuance, or benchmark timing functions.
    key='x'*43
    end='<｜hy_end:opensource｜>'
    schema=json.dumps(tools,ensure_ascii=False,separators=(',',':')).encode()
    cuts={}
    for turn,(text,ids) in table.items():
        atom=tok.special[end]
        first=ids.index(atom)+1
        system=text[:text.index(end)+len(end)]
        # Choose the last *tokenized delimiter* that ends within the bound.
        tail=text[:131072].rsplit(end,1)
        history=tail[0]+end if len(tail)==2 else system
        history_ids=tok.encode(history)
        check(history_ids[-1]==atom and history_ids==ids[:len(history_ids)]
              and tok.encode(system)==ids[:first],'not an exact delimiter prefix')
        cuts[turn]=system,first,history,history_ids
    result={}
    for n in (1,2,4):
        for label in ('base','system','history'):
            for lane in range(4):
                state=OrderedDict()
                prefix=None
                for i in range(8):
                    text=table[lane,i][0]
                    system,first,history,ids=cuts[lane,i]
                    used=0
                    if label=='base':
                        result[n,label,lane,i]=(0,0,0)
                        continue
                    if prefix is not None:
                        check(text.startswith(prefix[:len(system)]) and prefix.startswith(system),
                              'unexpected system change')
                        used=stored if text.startswith(prefix) else first
                    if label=='system':
                        payload=len(key)+len(chat.identity)+len(system.encode())+len(schema)+first*4
                        prefix,stored=system,first
                        state[key]=payload
                    else:
                        def cost(value,tokens):
                            packed=array('I',tokens).tobytes()
                            entry=Prefix(chat.identity,schema,value,len(system),first,packed)
                            return sum(sys.getsizeof(x) for x in (entry,chat.identity,schema,value,
                                                                  len(system),first,packed,key))
                        size=cost(history,ids)
                        if size>(2<<20)//n:
                            size=cost(system,ids[:first])
                            history,ids=system,ids[:first]
                        check(0<size<=(2<<20)//n,'unbounded private entry')
                        if prefix!=history:
                            state.pop(key,None)
                            state[key]=size
                        prefix,stored=history,len(ids)
                    result[n,label,lane,i]=(used,state[key],sys.getsizeof(state))
    return result


def summarize(rows,registration,table,usage):
    trials=defaultdict(list)
    schedule=[(n,*item) for n in (1,2,4) for item in registration['schedule'][str(n)]]
    check(len(rows)==len(schedule)==72,'missing or duplicated arm')
    for row,(n,k,order,c,b,first) in zip(rows,schedule,strict=True):
        check((c,b) in PAIRS and first in (0,1) and
              canonical([row[t] for t in ('clients','block','order','control','candidate')])
              ==canonical([n,k,order,c,b]),'change to registered schedule')
        check(set(row)=={'clients','block','order','control','candidate','legs','ratios'},
              'unknown trial data')
        lanes={actor for actor,_ in order}
        check(len(lanes)==n and len(order)==8*n and all(
             [j for i,j in order if i==actor]==list(range(8)) for actor in lanes),'incorrect lane schedule')
        outer,inner=(b,c) if first else (c,b)
        legs=row['legs']
        check([leg['arm'] for leg in legs]==[outer,inner,outer],'wrong sandwich orientation')
        for leg in legs:
            label=leg['arm']
            models={i:(0,0) for i in lanes}
            total=reused=hits=peak=meta=0
            for actor,j in order:
                length=len(table[actor,j][1])
                count,payload,mapping=usage[n,label,actor,j]
                check(0<=count<=length,'impossible ID reuse')
                total+=length
                reused+=count
                hits+=int(bool(count))
                models[actor]=(payload,mapping)
                peak=max(peak,sum(v[0] for v in models.values()))
                meta=max(meta,sum((v[1] or (sys.getsizeof(OrderedDict()) if label!='base' else 0))
                                  for v in models.values()))
            check(all(type(leg[m]) is int and leg[m]>0 for m in (*TIMES,'render_ns')) and
                  leg['render_ns']+leg['encode_ns']==leg['total_ns'],'invalid timing')
            known=dict(arm=label,ids=total,hits=hits,reused=reused,peak_accounted_bytes=peak,
                       peak_mapping_bytes=meta)
            check(canonical({k:v for k,v in leg.items() if k not in (*TIMES,'render_ns')})==canonical(known),
                  'different prefix, entry storage, hit count or prompt ID total')
        ratios={}
        for m in TIMES:
            a,middle,z=[leg[m] for leg in legs]
            value=(a+z)/(2*middle)
            ratios[m]=1/value if first else value
        check(canonical(row['ratios'])==canonical(ratios),'forged ratio')
        trials[n,c,b].append(row)
    comparisons=[]
    for n in (1,2,4):
        for c,b in PAIRS:
            group=trials[n,c,b]
            orientations=Counter(t['legs'][0]['arm'] for t in group)
            lanes=Counter(lane for trial in group for lane,_ in trial['order'])
            check(len(group)==8 and orientations=={c:4,b:4} and set(lanes.values())=={16*n}
                  and len(lanes)==4,'unbalanced comparison')
            stats={}
            for metric in TIMES:
                values=[trial['ratios'][metric] for trial in group]
                rng=random.Random(f'1229:{c}:{b}:{n}:{metric}')
                draws=sorted(median(values[int(rng.random()*8)] for _ in range(8)) for _ in range(10000))
                stats[metric]=dict(median=median(values),interval95=[draws[249],draws[9749]])
            candidate=[leg for t in group for leg in t['legs'] if leg['arm']==b]
            comparisons.append(dict(clients=n,control=c,candidate=b,ratios=stats,
                median_reused_ids=median(t['reused'] for t in candidate),
                median_total_ids=median(t['ids'] for t in candidate),
                peak_accounted_bytes=max(t['peak_accounted_bytes'] for t in candidate),
                peak_mapping_bytes=max(t['peak_mapping_bytes'] for t in candidate)))
    return comparisons


def leave_one_out(rows):
    """Drop whole brackets involving one source. Four-client rows contain all four."""
    out=[]
    for n in (1,2,4):
        for control,candidate in PAIRS:
            subset=[t for t in rows if (t['clients'],t['control'],t['candidate'])==(n,control,candidate)]
            without=[]
            for actor in range(4):
                group=[t for t in subset if actor not in {i for i,j in t['order']}]
                check(len(group)==8-2*n,'unbalanced leave-one-out subset')
                if group:
                    without.append(median(t['ratios']['total_ns'] for t in group))
            out.append(dict(clients=n,control=control,candidate=candidate,retained_per_drop=8-2*n,
                            medians=without,reason=None if without else 'all four in every bracket'))
    return out


def stable(inputs):
    check(all(raw==path.read_bytes() for path,raw in inputs),'inputs changed during verification')


def verify(args):
    preregistered=args.registration.read_bytes()
    record=strict_json(preregistered)
    check(sha256(preregistered).hexdigest()==REGISTERED and record['source_sha256']==sources() and
          record['bootstrap']==10000 and record['seed']==122929 and record['blocks']==8
          and len({v for ids in record['references'].values() for v in ids.values()})==64,
          'unregistered schedule, overlapping cohort or changed inputs')
    target=args.input/'blocks.jsonl'
    raw=target.read_bytes()
    check(raw.endswith(b'\n'),'truncated trailing row')
    rows=[strict_json(line) for line in raw.splitlines()]
    report=args.input/'summary.json'
    receipt=report.read_bytes()
    summary=strict_json(receipt)
    _,tools,tok,chat,table=references(args.cohort)
    checks=commitments(table)
    check(checks==record['references'][args.cohort],'unrecognized prompt receipts')
    usage=expected(table,tools,tok,chat)
    stats=summarize(rows,record,table,usage)
    actual=dict(scope='CPU ONLY. Local serialized prompt rendering and tokenization.',
        primary='total_ns control/candidate',blocks=8,seed=122929,bootstrap=10000,
        cohort=args.cohort,registration=REGISTERED,promotion=False,model_measurements=0,
        source_sha256=sources(),blocks_sha256=sha256(raw).hexdigest(),exact_references=checks,
        installed_equal_ids=sum(len(ids) for text,ids in table.values()),comparisons=stats)
    check(canonical(summary)==canonical(actual),'unreproducible comparison')
    challenges=[]
    for name in ('missing','duplicate','order','flip','sum','zero','payload','ids','reuse','mapping','ratio'):
        altered=deepcopy(rows)
        first=altered[0]
        if name=='missing':
            altered.pop()
        if name=='duplicate':
            altered[-1]=altered[0]
        if name=='order':
            first['order'].reverse()
        if name=='flip':
            first['legs'].reverse()
            first['legs'][0],first['legs'][1]=first['legs'][1],first['legs'][0]
        if name=='sum':
            first['legs'][0]['total_ns']+=1
        if name=='zero':
            first['legs'][0]['cpu_ns']=0
        if name=='payload':
            first['legs'][1]['peak_accounted_bytes']+=1
        if name=='mapping':
            first['legs'][1]['peak_mapping_bytes']+=1
        if name=='ids':
            first['legs'][0]['ids']+=1
        if name=='reuse':
            first['legs'][1]['reused']+=1
        if name=='ratio':
            first['ratios']['total_ns']*=2
        try:
            summarize(altered,record,table,usage)
        except ValueError:
            challenges.append(name)
        else:
            raise AssertionError('accepted changed '+name)
    inputs=[(args.registration,preregistered),(target,raw),(report,receipt)]
    for path,original in inputs:
        try:
            stable([(path,original+b' ')])
        except ValueError:
            challenges.append('changed-buffer-'+path.name)
        else:
            raise AssertionError('mismatched evidence buffer accepted')
    sensitivity=leave_one_out(rows)
    check(sources()==record['source_sha256'],'sources changed during verification')
    stable(inputs)
    return dict(status='PASS',scope='Independent CPU replay reconstruction',cohort=args.cohort,
        measured_model_rates=0,promotion=False,summary_sha256=sha256(receipt).hexdigest(),
        blocks_sha256=sha256(raw).hexdigest(),leave_one_source_out=sensitivity,validator_sha256=sha(Path(__file__)),
        registration=REGISTERED,bootstrap=10000,comparisons=len(stats),brackets=len(rows),
        replayed_ids=sum(leg['ids'] for t in rows for leg in t['legs']),
        reference_ids=actual['installed_equal_ids'],negative_cases=challenges)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ('input','out','registration'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--cohort',choices=['screen','holdout'],required=True)
    a=p.parse_args()
    check(all(path.resolve().is_relative_to((ROOT/'tools').resolve()) for path in
              (a.input,a.out,a.registration)),'private CPU evidence only')
    result=verify(a)
    with a.out.open('x') as out:
        json.dump(result,out,indent=2)
    print(json.dumps(result))
