"""One exact-size, cold prompt. Build an unambiguous single-sequence retrieval case."""
from pathlib import Path
import random,json,sys,urllib.request,time
sys.path.insert(0,'/srv/dev/opt/vegajet-hy41/current')
from hy41_text import Tokenizer,Chat
def build(c):
    rng=random.Random(1229)
    t=Tokenizer()
    title='Below are ledger entries. Retrieve only the seven designated keys.\n'
    end='\nGive the exact code for each key A through G in order as seven lines. No commentary.'
    rendered=Chat().render([dict(role='user',content=title+'!SPLIT!'+end)],None,'no_think')
    head,tail=map(t.encode,rendered.split('!SPLIT!'))
    size=c-4096
    body=[]
    for i in range(size//9):
        body+=t.encode(f'Item {i} has {rng.randrange(10,990)} brass rivets in aisle {rng.randrange(1,99)}.\n')
        if len(body)>=size:break
    ids=head+body[:size-len(head)-len(tail)]+tail
    codes=[]
    for name,p in zip('ABCDEFG',[1,10,25,50,75,90,99]):
        code='XZ-'+str(rng.randrange(100000,999999))
        codes.append(code)
        fact=t.encode(f'\nDesignated key {name} has exact code {code}.\n')
        j=size*p//100
        ids[j:j+len(fact)]=fact
    assert len(ids)==size
    return ids,codes
def trial(port,c):
    ids,codes=build(c)
    url=f'http://127.0.0.1:{port}/v1/completions'
    data=dict(prompt=ids,max_tokens=4096,return_token_ids=True,drafts=True,prefix_cache='off')
    print('depth start',len(ids),time.time(),flush=True)
    req=urllib.request.Request(url,json.dumps(data).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=7500) as f:r=json.load(f)
    text=r['choices'][0]['text']
    print('depth',json.dumps(dict(codes=codes,hits=sum(x in text for x in codes),ordered=all(text.find(x)>=0 for x in codes) and [text.index(x) for x in codes]==sorted(text.index(x) for x in codes),usage=r['usage'],timings=r['timings'],answer=text[:400])),flush=True)
if __name__=='__main__':print(len(build(262144)[0]))
