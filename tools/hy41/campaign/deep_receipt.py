# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-check selected D01/D02 instrumentation and raw completions."""
from array import array
import hashlib
import math
import re
from adapter_timing import timing_records
from deep_inputs import grade,hy41_text
from live import require

AUDIT='D01_D02_AUDIT'
ROUND=re.compile(r'HY41ROUND case=(\S+) at=(\d+) available=([1-4]) width=([1-4]) taken=([0-3]) copy=([01]) model=([01]) indexed=([01]) slots=([0-3]) proposals=(\d+),(\d+),(\d+)')
DECODE=re.compile(r'HY41DECODE case=(\S+) index=([01]) deep=([01]) eligible=([01]) lookups=(\d+) hits=(\d+) screen_per_rank=(\d+) refine_per_rank=(\d+) index_us=(\d+\.\d{3}) scan_us=(\d+\.\d{3})')


def recent(seq,raw,stop,want):
    """Find the latest occurrence of the longest suffix, including overlaps.

    All positions refer to token starts. bytes.rfind can match a byte inside
    a token, so skip unaligned candidates without skipping valid predecessors.
    No search or return value may observe a future commit.
    """
    def find(n):
        key=raw[(stop-n)*4:stop*4]
        end=(stop-1)*4
        while True:
            i=raw.rfind(key,0,end)
            if i<0:return -1
            if i%4==0:return i//4+n
            end=i+len(key)-1
    if stop<6:return ()
    lo,hi=5,min(16,stop-1)
    found=find(lo)
    if found<0:return ()
    while lo<hi:
        mid=(lo+hi+1)//2
        at=find(mid)
        if at<0:hi=mid-1
        else:lo,found=mid,at
    period=stop-found
    return tuple(seq[found+i%period] for i in range(want))


def relay_age(fourth,one,k):
    """HY41 k4, relay from two rows. Warm plain steps are absent for this arm."""
    # Native age_or_clear runs inside pass(), AFTER SKIP decided the width.
    # The last row is always oldest since every pass writes a contiguous prefix.
    if max(fourth,one)>=700:fourth=one=0
    return (0 if k==4 else fourth+1, 0 if k==1 and one<500 else one+1)


def ordered(log,record,ctr,deep,eligible,summary,prompt):
    """Reconstruct actual pre-confidence and submitted widths from every round."""
    events=[s for s in log.splitlines() if 'HY41ROUND' in s]
    key=record['native_case']
    first=record['prompt']
    stop=first+record['budget']-1
    seq=array('I',prompt)
    require(seq.itemsize==4 and len(seq)==first and
            hashlib.sha256(seq).hexdigest()==record['sha256'],'unbound prompt for pass replay')
    seq.extend(record['ids'])
    if record.get('eos') is not None:seq.append(record['eos'])
    raw=seq.tobytes()
    require(len(events)==ctr['rounds']>0 and stop+1<=1048573,'missing or unsupported pass history')
    require('\n'.join(events+[summary]) in log and
            log.index('HY41V2 BEGIN case='+key+' ')<log.index(events[0]),'reordered or detached passes')
    width_bins=[0]*4
    taken_bins=[0]*4
    # A cold prompt is read through n-1, which is independently verified
    # by a one-row pass before the first decode round at n.
    passes=rows=int(deep and first-1>=655360)
    pos=first
    indexed_count=copies=copy_offers=copy_accepts=0
    models=[]
    slots_run=[0,0,0]
    fourth,one=relay_age(0,0,1)  # cold M1 verification of the final prompt token
    for line in events:
        m=ROUND.fullmatch(line)
        require(m and m[1]==key,'foreign or unparseable pass')
        at,available,k,taken,copy,model,lookup,slots,*drafts=map(int,m.groups()[1:])
        require(at==pos and available==min(4,stop-pos) and taken<k<=available,
                'pass position, remaining budget or acceptance mismatch')
        require(at+1+taken<len(seq) and all(0<=x<120832 for x in drafts) and
                not any(drafts[k-1:]),'out of range proposal or commit')
        try_draft=bool(record['drafts'] and available>1)
        require(copy+model==int(try_draft) and lookup==int(try_draft and eligible) and
                (not copy or k==available) and (try_draft or k==1),
                'missing proposal, copy or lookup before confidence clipping')
        expected=recent(seq,raw,at+1,available-1) if try_draft else ()
        require(bool(expected)==bool(copy) and (not copy or tuple(drafts[:k-1])==expected),
                'different copy source or submitted suffix')
        if model:
            require(fourth<500 or (slots==3 and k==available),
                    'omitted required fourth-row refresh')
            require(slots>0 and min(available,slots)<=k<=min(available,slots+int(slots==3)),
                    'computed slots inconsistent with confidence and remaining capacity')
            slots_run[slots-1]+=1
        else:require(slots==0,'unrequested model slots')
        accepted=0
        for candidate in drafts[:k-1]:
            value=seq[at+1+accepted]
            if value in (120000,120025) or candidate!=value:break
            accepted+=1
            require(at+1+accepted<len(seq),'accepted beyond recorded history')
        require(accepted==taken,'incorrect proposal acceptance prefix')
        indexed_count+=lookup
        if model:models.append(at)
        copies+=copy
        copy_offers+=copy*(k-1)
        copy_accepts+=copy*taken
        width_bins[k-1]+=1
        taken_bins[taken]+=1
        if deep and at>=655360:
            passes+=1
            rows+=k
        fourth,one=relay_age(fourth,one,k)
        pos+=1+taken
    commits=len(record['ids'])+int(record.get('eos') is not None)
    require(pos==first+commits-1 and commits<=record['budget'] and
            ctr['spec']==[commits-1,len(events),*width_bins,*taken_bins] and
            sum(i*v for i,v in enumerate(width_bins))==record['timings']['drafts_offered'],
            'pass counts disagree with committed response or SPEC histogram')
    require(copies==ctr['copy_rounds'] and copy_offers==ctr['copy_offered'] and
            copy_accepts==ctr['copy_taken'] and len(models)==ctr.get('steps',0) and
            slots_run==ctr['slots'] and len(set(ctr.get('positions',[])))==min(5,len(models))
            and set(ctr.get('positions',[]))<=set(models),'proposal source attribution mismatch')
    return indexed_count,12*passes,12*rows,hashlib.sha256('\n'.join(events).encode()).hexdigest()


def decode(log,record,ctr,tag,arm,prompt):
    lines=[line for line in log.splitlines() if 'HY41DECODE' in line]
    if tag!=AUDIT:
        require(not lines and 'HY41ROUND' not in log,'unexpected audit engine')
        return None
    require(len(lines)==1,'missing or duplicate D01/D02 counters')
    line,=lines
    m=DECODE.fullmatch(line)
    key=record['native_case']
    require(m and m[1]==key and log.index('HY41V2 BEGIN case='+key+' ')<log.index(line)<
            log.index('HY41V2 END case='+key+' '),'unbound D01/D02 case')
    idx,deep,eligible,lookups,hits,screen,refine=map(int,m.groups()[1:8])
    ia,scalar=map(float,m.groups()[8:])
    n=record['prompt']
    eligible_expected=bool('D01' in arm and n>=60000 and record['budget']-1>=64)
    require(idx==int('D01' in arm) and deep==int('D02' in arm) and eligible==int(eligible_expected),
            'wrong active D selector or cutoff')
    require(ctr and n>=8192 and record['budget']>=2 and record['cache']=='off','wrong D audit fixture')
    rounds=ctr['rounds']
    widths=ctr['spec'][2:6]
    require(all(math.isfinite(x) and x>=0 for x in (ia,scalar)) and hits<=lookups<=rounds,
            'invalid D01 diagnostics')
    attempts,passes,refinements,pass_sha=ordered(log,record,ctr,deep,eligible,line,prompt)
    require(lookups==attempts and hits==(ctr['copy_rounds'] if eligible else 0),
            'lookup coverage does not match ordered decode passes')
    if attempts:
        require(ia>0 and scalar>0,'missing indexed proposal comparison')
    else:
        require(lookups==hits==ia==scalar==0,'indexed work outside D01 admission')
    require((screen,refine)==(passes,refinements),'incorrect screening or refinement count')
    return dict(case=key,index=idx,deep=deep,eligible=eligible,lookups=lookups,hits=hits,
                screen_per_rank=screen,refine_per_rank=refine,index_us=ia,scan_us=scalar,
                four_row_rounds=widths[3],rounds=rounds,observation_only=True,
                pass_sha256=pass_sha,line_sha256=hashlib.sha256(line.encode()).hexdigest())

def adapter(log,s):
    """The service prints exactly one aggregate for one accepted raw request."""
    rows=[row for row,_ in timing_records(log)]
    expected=dict(prompt_tokens=s['prompt'],completion_tokens=len(s['ids']),**s['timings'])
    require(len(rows)==1 and grade.canonical(rows[0])==grade.canonical(expected),
            'missing or changed adapter timing receipt')
    tm=s['timings']
    require(tm['first_token_ms']+tm['decode_ms']<=1000*s['wall']+2 and
            tm['queue_ms']<=tm['first_token_ms']+1,'wire timings outside measured wall')


def visible(tok,ids,finish):
    p=hy41_text.Parser(tok,False)
    text=[]
    for token in ids:
        for kind,s in p.feed(token):
            if kind=='content':text.append(s)
    for kind,s in p.end(finish):
        if kind=='content':text.append(s)
    require(not p.calls,'unrequested tool action')
    return ''.join(text)


def align(tok,case,wire,tr,ctx):
    ids=wire['token_ids']
    b,e=tr['begin'],tr['end']
    require(len(wire['choices'])==1 and type(ids) is list and all(type(i) is int for i in ids),
            'wrong raw choice count or ID type')
    choice,=wire['choices']
    finish=choice['finish_reason']
    require(finish==e['reason'] and finish in ('stop','length'),'missing native finish')
    native=[r['id'] for r in tr['rows']]
    stops={tok.special[x] for x in ('<｜hy_end:opensource｜>','<｜hy_start:opensource｜>')}
    eos=native[-1] if finish=='stop' else None
    require((eos in stops and len(native)<=case.budget) or (finish=='length' and len(native)==case.budget),
            'incomplete raw response or stop not on native boundary')
    require(not stops.intersection(ids) and ids+([] if eos is None else [eos])==native,
            'missing or unexpected committed token')
    require(choice['text']==visible(tok,ids,finish),'completion text disagrees with token IDs')
    n=len(case.prompt)
    tm=wire['timings']
    expected=dict(prompt_tokens=n,completion_tokens=len(ids),total_tokens=n+len(ids),
                  prompt_tokens_details=dict(cached_tokens=0))
    require(grade.canonical(wire['usage'])==grade.canonical(expected)
            and tm['prefix_source']==b['source']=='miss' and tm['reused_tokens']==b['reused']==0,
            'usage or cache drift')
    require(n+case.budget<=ctx and b['prompt']==n and b['input']==case.identity()['input']
            and b['context']==ctx and b['budget']==case.budget and b['cache']=='off'
            and b['drafts']==int(case.drafts) and b['reset']==1,'different native request')
    for key in ('prompt_ms','queue_ms','first_token_ms','decode_ms'):
        value=tm[key]
        require(type(value) in (float,int) and math.isfinite(value) and value>=0,'bad timer '+key)
    require(tm['first_token_ms']>=tm['prompt_ms']-1 and (len(native)<=1 or tm['decode_ms']>0),
            'inconsistent response timings')
    require(tm['prompt_ms']>0 and tm['prompt_tokens_per_second']==round(1000*n/tm['prompt_ms'],1),
            'wrong prompt rate')
    if len(ids)>1:
        require(tm['tokens_per_second']==round(1000*(len(ids)-1)/tm['decode_ms'],1),'decode rate mismatch')
    return dict(ids=ids,eos=eos,finish=finish,usage=wire['usage'],timings=tm,
                text_sha256=hashlib.sha256(choice['text'].encode()).hexdigest())
