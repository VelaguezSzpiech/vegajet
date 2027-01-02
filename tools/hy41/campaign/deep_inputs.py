#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Long-context serial controls. Generate all token IDs and answers before admission."""
from array import array
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import depth_matrix
from live import BUILD, HERE, PROJECT, Case, require

PLAN=PROJECT/'long-context-plan'
QUALITY=HERE.parent/'quality'
sys.path.insert(0,str(BUILD))
import hy41_text
sys.path.insert(0,str(QUALITY))
import grade

LENGTHS=(8192,59999,60000,60001,65536,190463,190464,190465,200000,250000,
         258048,520192,655359,655360,655361,980144,1044480)
STAGES=('depth','ledger','dependency','last','reserve','coding','edit','json','repeat','csv')
VERSION='hy41-depth-v1'
CSV='Write a Python function to parse a CSV file into a list of typed records. Include type hints and thorough unit tests.'


def tokenizer():
    require(Path(hy41_text.__file__).resolve()==(BUILD/'hy41_text.py').resolve(),'wrong tokenizer')
    tok=hy41_text.Tokenizer()
    return tok,hy41_text.Chat(tokenizer=tok)


def historic(ctx):
    """Call the original depth.build verbatim, with the selected pack already imported."""
    spec=importlib.util.spec_from_file_location('original_depth',PLAN/'depth.py')
    module=importlib.util.module_from_spec(spec)
    paths=sys.path.copy()
    try:spec.loader.exec_module(module)
    finally:sys.path[:]=paths
    require(module.Tokenizer is hy41_text.Tokenizer,'different historic tokenizer')
    ids,codes=module.build(ctx)
    require(len(ids)==ctx-4096 and len(set(codes))==7,'invalid original depth prompt')
    return ids,codes


def code_filler(tok,n,seed,kind):
    rnd=random.Random(seed)
    vocabulary=[]
    for i in range(512):
        if kind=='json':
            line=json.dumps(dict(shard=i,batch=i*17%43,description='idle item',
                                 status='cached' if i%2 else 'loaded'),separators=(',',':'))+'\n'
        elif kind=='edit':
            line=f'@@ -{i},1 +{i},1 @@\n-assert sample({i}) == {i-1}\n+assert sample({i}) == {i}\n'
        else:
            line=f'    def test_row_{i}(self):\n        self.assertEqual(fetch({i}, {i*7%79}), {i%13})\n\n'
        vocabulary.append(tok.encode(line))
    ids=array('I')
    while len(ids)<n:ids.extend(vocabulary[rnd.randrange(len(vocabulary))])
    return ids[:n]


def split_text(tok,text):
    require(text.count('@@CONTENT@@')==1,'template lost file body')
    return tuple(array('I',tok.encode(t)) for t in text.split('@@CONTENT@@'))


def dependency(tok,chat,n,seed,slot):
    """Two related SQL modules with a tool response and seven dispersed requirements."""
    salt=seed+37*slot
    floor=salt%4+1
    lower=salt%5+2
    mult=2+salt%7
    minimum=1+salt%3
    bias=7+salt%11
    threshold=10+salt%31
    limit=2+salt%3
    active=f'release-{seed}-{slot}'
    rules=[
      f'events table columns are acct, seq, v. Exclude acct < {floor}.',
      f'Exclude rows with seq < {lower}. Each acct and seq pair is unique.',
      f'Each eligible value contributes v * {mult} to m. Drop null v before counting or adding.',
      f'Require at least {minimum} eligible rows per acct.',
      f'Subtract {bias} once from each account sum to obtain m. Retain negative results.',
      f'report.sql reads only the resulting stage(acct,m). Keep rows with m >= {threshold}.',
      f'Report acct,m ordered by m descending, then acct ascending. Return at most {limit} rows.']
    tools=[{'type':'function','function':dict(name='read',description='Read a repository file.',
           parameters=dict(type='object',properties={'path':{'type':'string'}},required=['path']))}]
    messages=[dict(role='user',content='Read migrations.log to implement the analytics schema change.'),
              dict(role='assistant',content='',tool_calls=[dict(id='load_log',type='function',
                  function=dict(name='read',arguments=dict(path='migrations.log')))]),
              dict(role='tool',tool_call_id='load_log',
                   content='Archived build notes and schema decisions. Only FINAL entries for '+active+
                           ' apply.\n@@CONTENT@@\nEnd of log.'),
              dict(role='user',content='Implement the two SQLite queries from the seven FINAL entries for '+active+
                '. Return only a single JSON object with string values for events.sql and report.sql, without fences. '
                'events.sql must query events and return acct,m for all qualifying accounts, ordered by acct ascending. '
                'report.sql must query stage alone. No write operations or extra tools.')]
    head,tail=split_text(tok,chat.render(messages,tools,'no_think'))
    ids=code_filler(tok,n,salt,'coding')
    ids[:len(head)]=head
    ids[-len(tail):]=tail
    loc=[]
    def place(at,text):
        block=array('I',tok.encode('\n'+text+'\n'))
        require(len(head)<at and at+len(block)<n-len(tail) and
                all(x+size<=at or at+len(block)<=x for x,size in loc),'overlapping requirements')
        ids[at:at+len(block)]=block
        loc.append((at,len(block)))
    place(2042,'Superseded migration. Discard values below zero, then use a fixed tax of 999.')
    for j,(pct,rule) in enumerate(zip(depth_matrix.DEPTHS,rules,strict=True)):
        at=n*pct//100
        if pct==50:at=at//384*384-5
        place(at,f'FINAL {active} entry {j+1} of 7. {rule}')
    place(n-1024,'FINAL release-obsolete entry 7 of 7. Return one row only.')
    require(len(ids)==n and len(loc)==9,'truncated repository history')
    ref={'events.sql':f'SELECT acct,SUM(v*{mult})-{bias} AS m FROM events WHERE acct>={floor} '
                       f'AND seq>={lower} AND v IS NOT NULL GROUP BY acct HAVING COUNT(*)>={minimum} ORDER BY acct',
         'report.sql':f'SELECT acct,m FROM stage WHERE m>={threshold} ORDER BY m DESC,acct LIMIT {limit}'}
    tests=[]
    rnd=random.Random(salt)
    for k in range(9):
        events=[]
        for acct in range(floor-1,floor+6):
            vals=[None,-2,7,12,None,1000,0]
            rnd.shuffle(vals)
            for i,v in enumerate(vals[:2+k%6]):
                events.append([acct,lower-1+i,v])
        if k==0:events=[]
        if k==1:events=[[floor,lower+i,-1] for i in range(minimum)]
        if k==2:events=[[floor,lower+i,1 if i<minimum-1 else None] for i in range(minimum)]
        if k==3:
            events=[[floor-1,lower+i,99] for i in range(minimum)]
            events+=[[floor,lower+i,7] for i in range(-1,minimum)]
        rnd.shuffle(events)
        expected=[]
        for acct in sorted({e[0] for e in events if e[0]>=floor}):
            values=[v for a,s,v in events if a==acct and s>=lower and v is not None]
            if len(values)>=minimum:expected.append([acct,sum(values)*mult-bias])
        tests.append(('events.sql',events,expected))
        data=expected.copy()
        if k>=4:
            data=[[floor+i,threshold+j] for i,j in enumerate((-1,0,1,1,1,2,2,3)[:k])]
        if k==4:data=[[floor,threshold],[floor+1,threshold-1]]
        rnd.shuffle(data)
        answer=sorted((r for r in data if r[1]>=threshold),key=lambda r:(-r[1],r[0]))[:limit]
        tests.append(('report.sql',data,answer))
    return ids,SimpleNamespace(reference=ref,tests=tests,positions=loc,release=active)


def continuation(tok,chat,n,seed,kind):
    if kind=='repeat':return (44,13,22,17,46,16,92,881)*(n//8)+(44,13,22,17,46,16,92,881)[:n%8]
    prompt=('Use these archived integration fixtures as context.\n@@CONTENT@@\n'
            'Write a complete Python library that parses a CSV file into typed records with line-numbered errors. '
            'Handle quoted fields, blank lines, time zones, missing values and duplicate keys. Include a large '
            'set of parameterized tests, edge cases and docstrings. Return code only.')
    if kind=='json':prompt=prompt.replace('integration fixtures','JSON trace records')
    if kind=='edit':prompt=prompt.replace('integration fixtures','regression test diffs')
    head,tail=split_text(tok,chat.render([dict(role='user',content=prompt)],None,'no_think'))
    require(n>len(head)+len(tail),'length too short')
    return head+code_filler(tok,n-len(head)-len(tail),seed,kind)+tail


@dataclass
class Fixture:
    case:Case
    answers:object
    meta:dict


def make(a,tok,chat):
    n=a.ctx-4096
    budget=4096
    answers=None
    meta=dict(generator=VERSION,stage=a.stage,seed=a.seed,slot=a.slot,share=a.share,slots=a.slots,context=a.ctx)
    require(a.seed in depth_matrix.SEEDS and a.slots in (1,2,4,8) and 0<=a.slot<a.slots and
            a.share in (0,50,95) and (a.slots>1 or a.share==0),'invalid capacity family')
    require(a.stage=='ledger' or (a.slots,a.share,a.slot)==(1,0,0),'shared ledger only')
    if a.stage in ('repeat','coding','edit','json'):
        require(a.length in LENGTHS and a.budget in (64,65,128,512,1024),'invalid speed controls')
        n,budget=a.length,a.budget
        ids=continuation(tok,chat,n,a.seed,a.stage)
    else:
        require(a.length is None and a.budget is None,'natural request length and budget are fixed')
        if a.stage=='depth':
            require(a.seed==1229,'historic depth has one fixed seed')
            ids,answers=historic(a.ctx)
        elif a.stage=='ledger':
            source=depth_matrix.stream(tok,n,a.seed)
            private=depth_matrix.stream(tok,n,a.seed*100+a.slot)
            ids,answers=depth_matrix.build(tok,chat,source,private,a.seed,a.slot,a.ctx,a.share)
        elif a.stage=='dependency':
            ids,answers=dependency(tok,chat,n,a.seed,a.slot)
        elif a.stage=='last':
            n,budget=a.ctx-1,1
            ids=continuation(tok,chat,n,a.seed,'repeat')
        elif a.stage=='reserve':
            n,budget=250000,8192
            ids=continuation(tok,chat,n,a.seed,'coding')
        elif a.stage=='csv':
            ids=tok.encode(chat.render([dict(role='user',content=CSV)],None,'no_think'))
            n,budget=len(ids),160
        else:raise ValueError('unknown long case')
    require(len(ids)==n and n+budget<=a.ctx,'silent truncation or changed reservation')
    case=Case('serial',f'{a.stage}-{n}-{a.seed}-{a.slot}',tuple(ids),a.drafts,'off',budget)
    meta.update(case.identity())
    if answers is not None:
        obj=vars(answers) if a.stage=='dependency' else answers
        meta['oracle_sha256']=hashlib.sha256(grade.canonical(obj)).hexdigest()
    return Fixture(case,answers,meta)
