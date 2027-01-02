#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""T04 CPU differential tests at every retained boundary. No request goes to a service."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import random
import threading
import tracemalloc
from sys import getsizeof
from replay import ARCHIVE, Chat, ContinuationCache, Principal, ROOT, Tokenizer, check, sha, sources

TOOLS=[dict(type='function',function=dict(name='read',parameters=dict(type='object',
       properties=dict(path=dict(type='string'),line=dict(type='integer')))))]
KEY=b'template-fixture'


def test():
    pins=sources()
    tok=Tokenizer(ARCHIVE/'tokenizer.json')
    chat=Chat(tokenizer=tok)
    actor=Principal()
    cache=ContinuationCache(tok,principal=actor)
    cases=hits=0
    def verify(text,key=None,*,schema=TOOLS,template=KEY,hit=False,store=cache):
        nonlocal cases,hits
        expected=tok.encode(text)
        ids,ticket,count=store.encode(text,template,schema,key,principal=actor)
        check(expected==ids and bool(count)==hit,'incorrect tokenization or hit')
        check(0<=count<=len(ids) and store.bytes<=store.max_bytes and
              len(store.entries)<=store.max_entries and
              sum(v.size(k) for k,v in store.entries.items())==store.bytes,'entry accounting')
        if hit:
            check(ticket==key,'rekey on a hit')
        else:
            check(not ticket or key!=ticket,'caller-supplied ticket reused on a miss')
        cases+=1
        hits+=bool(count)
        return ticket,count
    start,end=cache.START,cache.END
    initial=start+'System 𐐷 δ'+end
    def user(text):
        return '<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>'+text+end
    task=initial+user('file.py')
    longer=task+user('ö second turn')
    key,_=verify(task)
    _,n=verify(longer,key,hit=True)
    check(n==len(tok.encode(task)),'previous full turn did not hit')
    _,n=verify(initial+user('new branch'),key,hit=True)
    check(n==len(tok.encode(initial)),'branch retained another user suffix')
    verify(task,'foreign')
    verify(task,key,template=b'new-template')
    verify(start+'new system'+end+user('file.py'),key)
    alternative=deepcopy(TOOLS)
    alternative[0]['function']['strict']=True
    verify(task,key,schema=alternative)
    props=alternative[0]['function']['parameters']['properties']
    order=deepcopy(TOOLS)
    order[0]['function']['parameters']['properties']=dict(reversed(list(props.items())))
    verify(task,key,schema=order)
    verify('no system '+end)
    verify(start+'unclosed')
    verify(start+'a'*cache.MAX_CHARS+end)
    for bits in (0,1,7,10,37,77,91):
        local=ContinuationCache(tok,principal=actor,window_chars=len(initial)+bits)
        ticket,_=verify(task,store=local)
        verify(longer,ticket,hit=True,store=local)
    small=ContinuationCache(tok,principal=actor,max_entries=2,max_bytes=1200)
    first,_=verify(task,store=small)
    second,_=verify(task,store=small)
    third,_=verify(task,store=small)
    check(first not in small.entries and third in small.entries,'bounded eviction')
    verify(task,first,store=small)
    tiny=ContinuationCache(tok,principal=actor,max_bytes=1)
    check(verify(task,store=tiny)==(None,0),'unbounded one-entry budget')
    tight=ContinuationCache(tok,principal=actor,max_bytes=1500)
    big=initial+user(' a'*5000)
    ticket,_=verify(big,store=tight)
    check(ticket and verify(big,ticket,hit=True,store=tight)[1]==len(tok.encode(initial)),
          'large history did not fall back to exact system IDs')
    for marker in (end+'<other>','<lead>'+end):
        class NewSpecial:
            encode=tok.encode
            special={**tok.special, marker:998877}
        strange=ContinuationCache(NewSpecial(),principal=actor)
        check(not strange.safe_cut and verify(task,store=strange)==(None,0),'unsafe tokenizer cut')
    first,_=verify(task)
    stranger=Principal()
    previous=tuple(cache.entries.items())
    for attempt in (None,stranger,'user',first):
        full,private,used=cache.encode(longer,KEY,TOOLS,first,principal=attempt)
        check(full==tok.encode(longer) and private is None and not used and
              tuple(cache.entries.items())==previous,'cross-principal history or mutation')
        cases+=1
    other=ContinuationCache(tok,principal=stranger)
    _,new_ticket,reused=other.encode(longer,KEY,TOOLS,first,principal=stranger)
    check(new_ticket!=first and not reused and tuple(cache.entries.items())==previous,
          'transferred bearer reached another principal')
    cases+=1
    rejected=cache.prepare(longer,KEY,TOOLS,first,principal=actor)
    check(rejected.reused and rejected.finish(admit=False) is None and
          tuple(cache.entries.items())==previous,'rejected request mutated private state')
    try:
        rejected.finish(admit=True)
    except RuntimeError:
        pass
    else:
        raise AssertionError('admitted a previously rejected request')
    for body in ('latin1','שלום','🦉'):
        text=initial+user(body*20)
        store=ContinuationCache(tok,principal=actor)
        token,_=verify(text,store=store)
        size=store.entries[token].size(token)
        for delta in (-1,0,1):
            bound=ContinuationCache(tok,principal=actor,max_bytes=size+delta)
            key,_=verify(text,store=bound)
            check(key and bound.entries[key].text==(initial if delta<0 else text),
                  'inexact retained entry budget')
    for effort in ('high','no_think'):
        history=[dict(role='system',content='Use UTF-8.'),dict(role='user',content='Read src/δ.py.')]
        rendered=chat.render(history,TOOLS,effort)
        ticket,_=verify(rendered,template=chat.identity)
        history.extend([dict(role='assistant',content='Done.'),dict(role='user',content='Why?')])
        verify(chat.render(history,TOOLS,effort),ticket,template=chat.identity,hit=True)
    rng=random.Random(1229)
    text=initial
    ticket,_=verify(initial)
    atoms=['🙂','\n','e\u0301','\x00','<','>','｜','\t','short',' Ḣ','δ',*list(tok.special)[:16]]
    for i in range(256):
        body=''.join(rng.choices(atoms,k=rng.randrange(24)))
        if i%11==0:
            text=initial
        text+=user(body)
        ticket,_=verify(text+body,ticket,hit=True)
    # Force two cache hits on the same entry to finish in the opposite order,
    # then test a genuine eviction before the old reader returns.
    class Paused:
        special=tok.special
        def encode(self,s):
            if 'HOLD' in s:
                entered.set()
                check(resume.wait(2),'held caller timed out')
            return tok.encode(s)
    for evict,growth in ((False,True),(True,True),(False,False),(True,False)):
        entered,resume=threading.Event(),threading.Event()
        racing=ContinuationCache(Paused(),principal=actor,max_entries=1)
        ticket,_=verify(task,store=racing)
        held=task+(user('HOLD') if growth else 'HOLD')
        other=task+user('OTHER')
        with ThreadPoolExecutor(1) as pool:
            future=pool.submit(racing.encode,held,KEY,TOOLS,ticket,principal=actor)
            check(entered.wait(2),'failed to pause one reader')
            second,_,used=racing.encode(other,KEY,TOOLS,None if evict else ticket,principal=actor)
            check(second==tok.encode(other) and bool(used)!=evict,'parallel fill mismatch')
            resume.set()
            ids,returned,count=future.result(timeout=3)
            check(ids==tok.encode(held) and returned is None and count>0,'stale concurrent hit or ticket')
        check((ticket in racing.entries)!=evict and
              next(iter(racing.entries.values())).text==other,'resurrected or replaced newer history')
        cases+=2
    # Retired entries may be referenced by in-flight requests. Account
    # separately for active payload and transient Python allocations.
    held=ContinuationCache(tok,principal=actor,max_entries=1)
    retained=task+user(' x'*16384)
    stamp,_=verify(retained,store=held)
    tracemalloc.start()
    try:
        pending=[held.prepare(retained+user('next '+str(i)),KEY,TOOLS,stamp,principal=actor)
                 for i in range(4)]
        _,_,_=held.encode(task,KEY,TOOLS,principal=actor)
        transient=tracemalloc.get_traced_memory()[1]
        check(all(p.finish(admit=True) is None for p in pending),'retired reader regained ticket')
        entries=held.usage()
        check(entries['entries']==1 and entries['mapping']==getsizeof(held.entries) and
              entries['payload']==sum(v.size(k) for k,v in held.entries.items()) and transient>0,
              'invalid active and transient allocation accounting')
    finally:
        tracemalloc.stop()
    # Match the exact requested tokenizer depth, without allocating any native KV.
    size=1048576
    lead=task+user('starter')
    atom=' a'
    repeated=tok.encode(atom)
    check(len(repeated)==1 and tok.encode(atom*16)==repeated*16,'unexpected repeated word split')
    run=size-len(tok.encode(lead+end))
    target=lead+atom*run+end
    full=tok.encode(target)
    check(len(full)==size,'long input length mismatch')
    key,_=verify(lead)
    expanded,_,used=cache.encode(target,KEY,TOOLS,key,principal=actor)
    check(expanded==full and used==len(tok.encode(lead)),'truncated long tokenizer input')
    check(pins==sources(),'source or installed files changed')
    return dict(status='PASS',scope='CPU prompt tokenizer only',differential_cases=cases,
        sequential_hits=hits,races=4,retired_readers=4,transient_python_bytes=transient,
        installed_entry_usage=entries,full_length_ids=len(full),native_context_proven=False,
        model_measurements=0,promotion=False,sources=pins)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    check(a.out.resolve().is_relative_to((ROOT/'tools').resolve()),'private output required')
    result=test()
    with a.out.open('x') as out:
        json.dump(result,out,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='sources'}))
