#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""T04 CPU benchmark on the private sprint. Retain only timing, counts and commitments."""
import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

HERE=Path(__file__).resolve().parent
HY=HERE.parents[1]
sys.path.insert(0,str(HY))
from hy41_text import Tokenizer, Chat, TemplateTokenCache, strict_json
from test_template_replay import bootstrap, digest
from rolling import ContinuationCache, Principal

ROOT=Path('/srv/dev-bulk/builds/hy41/cert-1229-1229')
PROJECT=Path('/srv/dev/projects/hy41-flash')
ARCHIVE=ROOT/'live5-readonly/build/engines/hy41'
CONTROL=Path('/srv/dev/opt/vegajet-hy41/bab54646-thermal90')
CACHES={'base':None,'system':TemplateTokenCache,'history':ContinuationCache}
PAIRINGS=(('base','system'),('system','history'),('base','history'))
METRICS=('encode_ns','total_ns','cpu_ns')
COHORTS={'screen':'ABCD','holdout':'EFGH'}
BLOCKS=8
SEED=122929


def check(condition,error):
    if not condition:
        raise ValueError(error)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def session(letter):
    if letter=='H':
        path,=(PROJECT/'archive/lanes/kexp/work/session').glob('*-astra-kexp.jsonl')
    else:
        path,=(PROJECT/'sprint-1227b/sessions').glob('*-'+letter+'.jsonl')
    return path


def sources():
    files=[HERE/'rolling.py',HERE/'replay.py',HY/'test_template_replay.py',HY/'hy41_text.py',
           HY/'chat_template.jinja',ARCHIVE/'tokenizer.json',CONTROL/'hy41_text.py',
           CONTROL/'chat_template.jinja',CONTROL/'tokenizer.json',
           PROJECT/'spg/src/tests/hy41_sprint/session_client.py',PROJECT/'spg/src/AGENTS.md']
    pins={str(i):sha(p) for i,p in enumerate(files)}
    for letter in ''.join(COHORTS.values()):
        pins[letter]=sha(session(letter))
    check(pins['6']=='36c9f683a5dcedb898185d63888706f80564df5aa75c15e005fc68c52058f826',
          'wrong installed parser control')
    check(pins['3']==sha(ARCHIVE/'hy41_text.py') and pins['4']==pins['7']==sha(ARCHIVE/'chat_template.jinja')
          and pins['5']==pins['8']=='2e3f3d22065c2be5765ce99ab2410411ae338b32ce809ea20dcdb61d00198e83',
          'wrong template, target parser or tokenizer')
    return pins


def inputs(cohort):
    cwd=Path.cwd()
    try:
        os.chdir(PROJECT/'spg/src')
        sys.path.insert(0,str(Path.cwd()/'tests/hy41_sprint'))
        from session_client import turns, TOOLS
        rows={k:turns(session(k),8) for k in COHORTS[cohort]}
        return {(i,j):row for i,group in enumerate(rows.values())
                for j,row in enumerate(group)},TOOLS
    finally:
        os.chdir(cwd)
        sys.path.pop(0)


def references(cohort):
    turns,tools=inputs(cohort)
    tok=Tokenizer(ARCHIVE/'tokenizer.json')
    chat=Chat(tokenizer=tok)
    ref=controls(turns,tools,tok,chat)
    return turns,tools,tok,chat,ref


def design(clients,*,seed=SEED):
    # Each comparison owns a distinct balanced orientation stream. Rotate
    # single- and dual-client subsets so every lane has equal representation.
    prefix=f'T04.v2/{seed}/{clients}/'
    actors=list(range(4))
    random.Random(prefix+'actors').shuffle(actors)
    matrix={}
    for c,b in PAIRINGS:
        orientations=[0,1]*(BLOCKS//2)
        random.Random(prefix+c+'/'+b).shuffle(orientations)
        matrix[c,b]=orientations
    for block in range(BLOCKS):
        shuffle=random.Random(prefix+str(block))
        lanes=[actors[(block+i)%4] for i in range(clients)]
        order=[(lane,n) for n in range(8) for lane in shuffle.sample(lanes,clients)]
        experiments=list(PAIRINGS)
        shuffle.shuffle(experiments)
        for control,candidate in experiments:
            yield block,order,control,candidate,matrix[control,candidate][block]


def commitments(references):
    return {f'{i}:{n}':digest(ids) for (i,n),(_,ids) in references.items()}


def freeze(path):
    pins=sources()
    refs={name:commitments(references(name)[4]) for name in COHORTS}
    seen={value for cohort in refs.values() for value in cohort.values()}
    check(len(seen)==64,'overlapping screen/holdout prompts')
    schedule={str(n):list(design(n)) for n in (1,2,4)}
    for clients in (1,2,4):
        for arm in PAIRINGS:
            bits=lambda seed:[t[-1] for t in design(clients,seed=seed) if t[2:4]==arm]
            check(sorted(bits(SEED))==[0]*4+[1]*4 and bits(SEED)!=bits(SEED+1),
                  'unbalanced or invariant block orientations')
    check(sources()==pins,'inputs changed during registration')
    value=dict(source_sha256=pins,references=refs,schedule=schedule,blocks=BLOCKS,
          seed=SEED,bootstrap=10000,primary='total_ns control/candidate',
          scope='Private CPU-only four-lane screen and disjoint confirmatory replay')
    with path.open('x') as out:
        json.dump(value,out,sort_keys=True,allow_nan=False)
    path.chmod(0o400)
    print('registration',sha(path),'unique reference prompts',len(seen))


def controls(turns,tools,tok,chat):
    spec=importlib.util.spec_from_file_location('reference_hy41_text',CONTROL/'hy41_text.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    base,old=module.Chat(),module.Tokenizer()
    result={}
    for key,body in turns.items():
        text=chat.render(body,tools,'high')
        ids=tok.encode(text)
        check(text==base.render(body,tools,'high') and ids==old.encode(text),'installed control mismatch')
        result[key]=(text,ids)
    check(set(result)=={(i,j) for i in range(4) for j in range(8)},'missing private turns')
    return result


def arm(label,order,turns,tools,ref,tok,chat):
    lanes={l for l,_ in order}
    owners={l:Principal() for l in lanes}
    caches={}
    for l in lanes:
        if label!='base':
            options={'principal':owners[l]} if label=='history' else {}
            caches[l]=CACHES[label](tok,max_bytes=(2<<20)//len(lanes),max_entries=64//len(lanes),**options)
    tickets={}
    ids_total=reused=hits=peak=mapping=compute=encoded=rendered=0
    for key in order:
        lane=key[0]
        cache=caches.get(lane)
        cpu=time.process_time_ns()
        start=time.perf_counter_ns()
        text=chat.render(turns[key],tools,'high')
        cut=time.perf_counter_ns()
        if cache is None:
            ids,count=tok.encode(text),0
        elif label=='history':
            ids,tickets[lane],count=cache.encode(text,chat.identity,tools,tickets.get(lane),principal=owners[lane])
        else:
            ids,tickets[lane],count=cache.encode(text,chat.identity,tools,tickets.get(lane))
        stop=time.perf_counter_ns()
        compute+=time.process_time_ns()-cpu
        rendered+=cut-start
        encoded+=stop-cut
        check(text==ref[key][0] and ids==ref[key][1],'byte or token drift')
        if cache:
            check(cache.bytes<=cache.max_bytes and len(cache.entries)<=cache.max_entries,'allocation overshoot')
            peak=max(peak,sum(v.bytes for v in caches.values()))
            mapping=max(mapping,sum(sys.getsizeof(v.entries) for v in caches.values()))
        reused+=count
        hits+=int(count>0)
        ids_total+=len(ids)
    if caches:
        check(hits==len(order)-len(tickets),'unexpected exact template miss')
    return dict(arm=label,render_ns=rendered,encode_ns=encoded,total_ns=encoded+rendered,
                cpu_ns=compute,ids=ids_total,reused=reused,hits=hits,peak_accounted_bytes=peak,
                peak_mapping_bytes=mapping)


def run(a):
    pins=sources()
    registration=strict_json(a.registration.read_bytes())
    registered=sha(a.registration)
    check(a.pin==registered and a.registration.stat().st_mode&0o222==0 and
          registration['source_sha256']==pins and registration['seed']==SEED
          and registration['blocks']==BLOCKS,'unregistered or changed replay')
    turns,tools,tok,chat,reference=references(a.cohort)
    ref=commitments(reference)
    check(ref==registration['references'][a.cohort],'different private references')
    rows,results=[],[]
    with (a.out/'blocks.jsonl').open('x') as raw:
        for clients in (1,2,4):
            schedule=list(design(clients))
            check(json.loads(json.dumps(schedule))==registration['schedule'][str(clients)],
                  'different block schedule')
            for n,(block,order,control,candidate,first) in enumerate(schedule):
                pair=(control,candidate)
                legs=[arm(pair[flip],order,turns,tools,reference,tok,chat)
                      for flip in (first,1-first,first)]
                trial=dict(clients=clients,block=block,order=order,control=control,
                           candidate=candidate,legs=legs,ratios={})
                for key in METRICS:
                    left,mid,right=[x[key] for x in legs]
                    ratio=(left+right)/(2*mid)
                    trial['ratios'][key]=1/ratio if first else ratio
                print(json.dumps(trial,allow_nan=False),file=raw,flush=True)
                rows.append(trial)
                if (n+1)%len(PAIRINGS)==0:
                    print('clients',clients,'block',block+1,'of',BLOCKS,flush=True)
            for c,b in PAIRINGS:
                selected=[r for r in rows if (r['clients'],r['control'],r['candidate'])==(clients,c,b)]
                stats={metric:bootstrap([r['ratios'][metric] for r in selected],
                          random.Random(f'1229:{c}:{b}:{clients}:{metric}')) for metric in METRICS}
                candidate=[leg for r in selected for leg in r['legs'] if leg['arm']==b]
                results.append(dict(clients=clients,control=c,candidate=b,ratios=stats,
                     median_reused_ids=statistics.median(r['reused'] for r in candidate),
                     median_total_ids=statistics.median(r['ids'] for r in candidate),
                     peak_accounted_bytes=max(r['peak_accounted_bytes'] for r in candidate),
                     peak_mapping_bytes=max(r['peak_mapping_bytes'] for r in candidate)))
    check(sources()==pins and sha(a.registration)==a.pin and len(rows)==len(PAIRINGS)*3*BLOCKS,'inputs changed or missing blocks')
    report=dict(scope='CPU ONLY. Local serialized prompt rendering and tokenization.',
        primary='total_ns control/candidate',blocks=BLOCKS,seed=SEED,bootstrap=10000,
        cohort=a.cohort,registration=registered,
        promotion=False,model_measurements=0,source_sha256=pins,blocks_sha256=sha(a.out/'blocks.jsonl'),
        exact_references=ref,installed_equal_ids=sum(len(ids) for text,ids in reference.values()),
        comparisons=results)
    with (a.out/'summary.json').open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    for result in results:
        print(result['clients'],result['control'],result['candidate'],result['ratios']['total_ns'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--registration',type=Path)
    p.add_argument('--pin')
    p.add_argument('--cohort',choices=COHORTS)
    p.add_argument('--freeze',action='store_true')
    a=p.parse_args()
    check(a.out.resolve().is_relative_to((ROOT/'tools').resolve()),'use fresh campaign storage')
    if a.freeze:
        check(not a.registration and not a.pin and not a.cohort,'unexpected replay options')
        freeze(a.out)
    else:
        check(a.registration and a.pin and a.cohort and
              a.registration.resolve().is_relative_to((ROOT/'tools').resolve()),'freeze both cohorts first')
        a.out.mkdir(mode=0o700,parents=True,exist_ok=False)
        run(a)
