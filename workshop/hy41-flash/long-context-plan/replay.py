"""Private, local token-only replay. No request bodies emitted."""
import os,sys,time,itertools,statistics
from pathlib import Path
from collections import OrderedDict,Counter
root=Path(__file__).resolve().parents[1]
os.chdir(root/'spg/src')
sys.path[:0]=['/srv/dev/opt/vegajet-hy41/current','tests/hy41_sprint']
from hy41_text import Chat,Tokenizer,Parser
from session_client import turns,TOOLS
T=Tokenizer()
C=Chat()
def common(a,b):
    return sum(1 for _ in itertools.takewhile(lambda p:p[0]==p[1],zip(a,b)))
def bench():
    groups=[turns(next((root/'sprint-1227b/sessions').glob('*-'+lane+'.jsonl')),8) for lane in 'ABCD']
    texts=[C.render(ms,TOOLS,'high') for batch in zip(*groups) for ms in batch]
    # Stable special-token delimiter. BPE pieces cannot span it.
    cut=min(common(texts[0],x) for x in texts)
    marker='<｜hy_end:opensource｜>'
    pos=texts[0].rfind(marker,0,cut)
    assert pos>=0 and marker in T.special
    pos+=len(marker)
    prefix=texts[0][:pos]
    start=time.perf_counter()
    ids=[T.encode(x) for x in texts]
    full=time.perf_counter()-start
    start=time.perf_counter()
    pre=T.encode(prefix)
    partial=[pre+T.encode(x[pos:]) for x in texts if x.startswith(prefix)]
    elapsed=time.perf_counter()-start
    assert partial==ids
    print('T04',len(pre),len(ids),sum(map(len,ids)),full,elapsed,flush=True)
    for page in [64,128,256]:
        for cap in [2,4,8]:
            for policy in ['LRU','second','cost']:
                saved=writes=evict=0
                state=OrderedDict()
                seen=Counter()
                for j,t in enumerate(ids):
                    k=j%4
                    seen[k]+=1
                    prev=state.pop(k,[])
                    keep=common(prev,t)//page*page
                    saved+=keep
                    if policy=='second' and seen[k]<2:continue
                    if len(state)==cap:
                        victim=next(iter(state)) if policy!='cost' else min(state,key=lambda k:len(state[k]))
                        state.pop(victim)
                        evict+=1
                    state[k]=t[:(len(t)-1)//page*page]
                    writes+=len(state[k])-keep
                print('C05',page,cap,policy,saved,writes,evict)
    for pg in [64,128,256]:
        private=shared=0
        for batch in zip(*(iter(ids),)*4):
            seen=set()
            for a in batch:
                for i in range(pg,len(a)+1,pg):
                    private+=1
                    # Identity is entire prefix, not merely the page contents.
                    import hashlib
                    if i==pg:h=hashlib.sha256()
                    h.update(bytes(str(a[i-pg:i]),'ascii'))
                    seen.add(h.digest())
            shared+=len(seen)
        print('M02',pg,private,shared,private-shared)
def tools():
    for value in ('héllo🙂','a\nb','{"nested":[1,2]}','0012','literal </arg_value:opensource> end','x<tool_call:opensource>y'):
        s='<tool_calls:opensource><tool_call:opensource>read<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>'+value+'</arg_value:opensource></tool_call:opensource></tool_calls:opensource>'
        p=Parser(T,False,TOOLS)
        import json
        try:
            calls=[v['function'] for i in T.encode(s) for k,v in p.feed(i) if k=='tool']
            print('T03',repr(value),calls==[{'name':'read','arguments':json.dumps({'path':value},ensure_ascii=False)}],calls)
        except Exception as e:print('T03',repr(value),repr(e))
    q=[dict(role='user',content='a'),dict(role='assistant',content='b',reasoning_content='privateMarker'),dict(role='user',content='c')]
    for mode in ('high','no_think'):
        for tools in (None,TOOLS):
            s=C.render(q,tools,mode)
            print('T02',mode,bool(tools),'privateMarker' in s,len(T.encode(s)))
tools()
bench()
