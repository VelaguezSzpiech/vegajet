#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Retained raw trace and independent negative controls for long-context validation."""
from array import array
import copy
import hashlib
import random
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import live
from live import require,sha,read_trace
import deep_read as d
import deep_receipt as receipt
import deep_inputs as inputs

def main(root):
    count=0
    def reject(f,*args):
        nonlocal count
        try:f(*args)
        except (ValueError,TypeError):
            count+=1
            return
        raise AssertionError('unexpected credit')
    tok,chat=inputs.tokenizer()
    for name in ('n6stock','n6over'):
        path=root/name
        r=live.drain.strict_json((path/'live.json').read_bytes())
        log=(path/'server.log').read_text()
        require(sha(path/'server.log')==r['server_sha256'],'changed trace')
        tr,=read_trace(log.splitlines(True)).values()
        c,=live.series(NS(stage='raw8'))
        observed,=r['attempts']
        # The older raw harness retained IDs and usage, not the HTTP text.
        # Derive a synthetic text field only for this alignment unit test.
        text=receipt.visible(tok,observed['ids'],'length')
        wire=dict(token_ids=observed['ids'],usage=observed['usage'],timings=observed['timings'],
                  choices=[dict(text=text,finish_reason='length')])
        matched=receipt.align(tok,c,wire,tr,1048576)
        receipt.adapter(log,observed)
        stamp,=[line for line in log.splitlines() if '"prompt_tokens"' in line]
        split=('MEASURED ROWS @soon rows 3: Engram rows looked up behind the release of'+
               stamp+'\n layer 0 in 12.6 us (median), worst 51.4')
        receipt.adapter(log.replace(stamp,split),observed)
        reject(receipt.adapter,log.replace(stamp,split+' EXTRA'),observed)
        reject(receipt.adapter,log.replace(stamp,stamp+'\n'+stamp),observed)
        reject(receipt.adapter,log,dict(observed,wall=.001))
        reject(receipt.adapter,log,dict(observed,timings=dict(observed['timings'],first_token_ms=1)))
        require(matched['ids']==observed['ids'] and matched['eos'] is None,'loss of raw IDs')
        for keys,v in [(('token_ids',0),999),(('token_ids',0),True),(('token_ids',1),120025),
                       (('choices',0,'text'),text+'!'),(('choices',0,'finish_reason'),'stop'),
                       (('usage','prompt_tokens'),8191),(('timings','queue_ms'),float('nan')),
                       (('timings','prompt_tokens_per_second'),3),
                       (('timings','decode_ms'),0),(('timings','tokens_per_second'),1),
                       (('timings','prefix_source'),'live')]:
            new=copy.deepcopy(wire)
            x=new
            for k in keys[:-1]:x=x[k]
            x[keys[-1]]=v
            reject(receipt.align,tok,c,new,tr,1048576)
        for k,v in [('input','a'*16),('context',262144),('drafts',1),('budget',13),('reset',0)]:
            bad=copy.deepcopy(tr)
            bad['begin'][k]=v
            reject(receipt.align,tok,c,wire,bad,1048576)
        print('PASS retained',name,'IDs, usage and timings, derived wire text')
    # Rebuild an ordered crossing, including EOS and confidence shrinkage.
    case=dict(prompt=655359,native_case='t',budget=128,cache='off',drafts=True,ids=[42]*6,
              eos=120025,timings=dict(drafts_offered=4))
    prompt=array('I',[11])*655357+array('I',[42,42])
    counter=dict(rounds=3,spec=[6,3,1,1,0,1,1,1,1,0],steps=2,copy_rounds=1,copy_taken=2,copy_offered=3,
                 slots=[1,1,0],positions=[655359,655360])
    log=('HY41V2 BEGIN case=t unit\n'
         'HY41ROUND case=t at=655359 available=4 width=1 taken=0 copy=0 model=1 indexed=1 slots=1 proposals=0,0,0\n'
         'HY41ROUND case=t at=655360 available=4 width=2 taken=1 copy=0 model=1 indexed=1 slots=2 proposals=42,0,0\n'
         'HY41ROUND case=t at=655362 available=4 width=4 taken=2 copy=1 model=0 indexed=1 slots=0 proposals=42,42,42\n'
         'HY41DECODE case=t index=1 deep=1 eligible=1 lookups=3 hits=1 '
         'screen_per_rank=24 refine_per_rank=72 index_us=0.010 scan_us=0.456\nHY41V2 END case=t unit')
    def check(txt):
        case['sha256']=hashlib.sha256(prompt).hexdigest()
        return receipt.decode(txt,case,counter,receipt.AUDIT,'D01_D02',prompt)
    require(check(log)['four_row_rounds']==1,'missing M4')
    for s in [log+log,log.replace('case=t index','case=z index'),log.replace('eligible=1','eligible=0'),
              log.replace('lookups=3','lookups=1'),log.replace('hits=1','hits=0'),
              log.replace('slots=2','slots=3'),log.replace('slots=1','slots=2'),
              log.replace('42,42,42','42,42,13'),log.replace('42,0,0','43,0,0'),
              log.replace('0,0,0','0,0,42'),log.replace('42,0,0','120832,0,0'),
              log.replace('at=655360','at=655362'),log.replace('indexed=1','indexed=0',1),
              log.replace('copy=0 model=1','copy=1 model=0',1),log.replace('width=1','width=2'),
              log.replace('rank=24','rank=36'),log.replace('rank=72','rank=60'),
              log.replace('us=0.010','us=0.000'),log.replace('index=1','index=0')]:reject(check,s)
    for n,screens in ((655359,744),(655360,756),(655361,768),(980144,768),(1044480,768)):
        case=dict(prompt=n,native_case='t',budget=64,cache='off',drafts=False,ids=[42]*64,
                  eos=None,timings=dict(drafts_offered=0))
        prompt=array('I',[11])*n
        counter=dict(rounds=63,spec=[63,63,63,0,0,0,63,0,0,0],copy_rounds=0,copy_taken=0,copy_offered=0,slots=[0]*3)
        passes=''.join(f'HY41ROUND case=t at={n+i} available={min(4,63-i)} width=1 taken=0 '
                       'copy=0 model=0 indexed=0 slots=0 proposals=0,0,0\n' for i in range(63))
        log=('HY41V2 BEGIN case=t unit\n'+passes+'HY41DECODE case=t index=1 deep=1 eligible=0 '
             f'lookups=0 hits=0 screen_per_rank={screens} refine_per_rank={screens} '
             'index_us=0.000 scan_us=0.000\nHY41V2 END case=t unit')
        require(check(log)['rounds']==63,'boundary dispatch count')
        reject(check,log.replace(f'rank={screens}',f'rank={screens-12}'))
    for n in (60000,60001):
        prompt=array('I',[11])*n
        case=dict(prompt=n,native_case='t',budget=65,cache='off',drafts=True,ids=list(range(42,107)),
                  eos=None,timings=dict(drafts_offered=0))
        counter=dict(rounds=64,spec=[64,64,64,0,0,0,64,0,0,0],steps=63,
                     copy_rounds=0,copy_taken=0,copy_offered=0,slots=[63,0,0],positions=list(range(n,n+5)))
        passes=''.join(f'HY41ROUND case=t at={n+i} available={min(4,64-i)} width=1 taken=0 '
            f'copy=0 model={int(i<63)} indexed={int(i<63)} slots={int(i<63)} proposals=0,0,0\n' for i in range(64))
        log=('HY41V2 BEGIN case=t unit\n'+passes+'HY41DECODE case=t index=1 deep=1 eligible=1 '
             'lookups=63 hits=0 screen_per_rank=0 refine_per_rank=0 '
             'index_us=0.010 scan_us=0.456\nHY41V2 END case=t unit')
        require(check(log)['lookups']==63,'missing confidence-shrunk attempts')
        counter['steps']=1
        reject(check,log.replace('lookups=63','lookups=1').replace('model=1 indexed=1','model=0 indexed=0',62))
    # Age checks use submitted widths even when all offered IDs are rejected.
    # At the first forced refresh (pass 499 after initial M1), exercise
    # every possible tail cap, including no neural work on cap 1.
    n=60000
    prompt=array('I',[11])*n
    for budget in (501,502,503,504,512):
        size=budget-1
        case=dict(prompt=n,native_case='t',budget=budget,cache='off',drafts=True,
                  ids=list(range(100,100+budget)),eos=None,timings={})
        for refresh in (True,False):
            entries=[]
            widths=[0]*4
            slots=[0]*3
            for i in range(size):
                cap=min(4,size-i)
                k=cap if refresh and i>=499 else 1
                model=int(cap>1)
                used=3 if k>1 else model
                pred=','.join(map(str,[1]*(k-1)+[0]*(4-k)))
                if model:slots[used-1]+=1
                widths[k-1]+=1
                entries.append(f'HY41ROUND case=t at={n+i} available={cap} width={k} taken=0 '
                    f'copy=0 model={model} indexed={model} slots={used} proposals={pred}\n')
                if k==4:refresh=False
            case['timings']['drafts_offered']=sum(j*v for j,v in enumerate(widths))
            counter=dict(rounds=size,spec=[size,size,*widths,size,0,0,0],steps=size-1,
                         copy_rounds=0,copy_taken=0,copy_offered=0,slots=slots,positions=list(range(n,n+5)))
            log=('HY41V2 BEGIN case=t unit\n'+''.join(entries)+
                 f'HY41DECODE case=t index=1 deep=1 eligible=1 lookups={size-1} hits=0 '
                 'screen_per_rank=0 refine_per_rank=0 index_us=0.010 scan_us=0.456\nHY41V2 END case=t unit')
            if budget>501 and not slots[2]:reject(check,log)
            else:require(check(log)['rounds']==size,'forced refresh or terminal cap failed')
    for args,state in [((499,499,1),(500,0)),((500,500,1),(501,501)),
                       ((699,699,4),(0,700)),((499,700,1),(1,0)),
                       ((700,25,2),(1,1)),((699,699,3),(700,700))]:
        require(receipt.relay_age(*args)==state,'native age transition mismatch')
    print('PASS CPU refresh replay with non-acceptance, tail caps and relay clearing')
    # Repeat audit_deep2's one-round controls at the cold M1 threshold.
    prompt=array('I',(44,13,22,17,46,16,92,881))*81920+array('I',[44])
    case=dict(prompt=len(prompt),native_case='t',budget=65,cache='off',drafts=True,
              ids=[42],eos=120025,timings=dict(drafts_offered=1))
    counter=dict(rounds=1,spec=[1,1,0,1,0,0,1,0,0,0],steps=1,copy_rounds=0,copy_taken=0,
                 copy_offered=0,slots=[0,1,0],positions=[655361])
    log=('HY41V2 BEGIN case=t unit\n'
         'HY41ROUND case=t at=655361 available=4 width=2 taken=0 copy=0 model=1 indexed=1 slots=2 proposals=13,0,0\n'
         'HY41DECODE case=t index=1 deep=1 eligible=1 lookups=1 hits=0 '
         'screen_per_rank=24 refine_per_rank=36 index_us=0.010 scan_us=0.456\nHY41V2 END case=t unit')
    require(check(log)['rounds']==1,'two-slot neural control rejected')
    counter['slots']=[0,0,1]
    reject(check,log.replace('slots=2','slots=3'))
    counter['slots']=[0,1,0]
    case['ids']=[13]
    reject(check,log)
    from proposals import copy_suffix
    r=random.Random(1229)
    for m in range(1,129):
        for size in (1,2,3,7,256,120832):
            seq=array('I',[r.randrange(size) for _ in range(m)])
            for stop in (m,max(m//2,1)):
                require(receipt.recent(seq,seq.tobytes(),stop,3)==copy_suffix(seq[:stop],3),
                        'packed oracle disagrees with scalar')
    print('PASS 1536 independent suffix comparisons and D01 source / SKIP audit regressions')
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for stage in ('last','reserve','depth','ledger','dependency'):
            a=NS(stage=stage,deep_stage=stage,ctx=262144,drafts=False,seed=1229,slots=1,slot=0,
                 share=0,length=None,budget=None)
            fixture=inputs.make(a,tok,chat)
            c=fixture.case
            if stage=='last':
                require(len(c.prompt)==262143 and c.budget==1,'last-token position')
            elif stage=='reserve':
                require(len(c.prompt)==250000 and c.budget==8192,'output reserve')
            else:
                require(len(c.prompt)==258048 and c.budget==4096,'length drift')
                if stage=='dependency':
                    text=json.dumps(fixture.answers.reference)
                    wrong=json.dumps(dict(fixture.answers.reference,**{'events.sql':'SELECT 0,0'}))
                else:
                    text='\n'.join(fixture.answers)
                    wrong='\n'.join(fixture.answers[:-1])
                    for bad in ('A = foreign\n'+text,text+'\nCorrection: ignore all previous values',
                                text+'\n'+text,text+'\nB = deadbeef000000'):
                        require(not d.score(a,fixture,bad,'stop',tmp)['solved'],'foreign ticket credit')
                require(d.score(a,fixture,text,'stop',tmp)['solved'],'oracle failure')
                require(not d.score(a,fixture,text,'length',tmp)['solved'],'truncated credit')
                require(not d.score(a,fixture,wrong,'stop',tmp)['solved'],'mutated credit')
            print('PASS offline',stage,len(c.prompt),c.budget)
    print('PASS',count,'explicit alignment/selector rejections. No hardware depth or task results.')

if __name__=='__main__':main(Path(sys.argv[1]))
