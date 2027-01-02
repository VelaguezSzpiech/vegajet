import random,json,sys
from pathlib import Path
sys.path.insert(0,'../v2/passive/build/engines/hy41')
from hy41_text import Tokenizer,Chat
t=Tokenizer()
r=Chat(tokenizer=t).render([dict(role='user',content='Below are ledger entries. Retrieve only the seven designated keys.\n!SPLIT!\nGive the exact code for each key A through G in order as seven lines. No commentary.')],None,'no_think')
head,tail=map(t.encode,r.split('!SPLIT!'))
for i in range(4):
 rng=random.Random(1229+i)
 body=[]
 for j in range(30000):
  body+=t.encode(f'Item {j} has {rng.randrange(10,990)} brass rivets in aisle {rng.randrange(1,99)}.\n')
  if len(body)>247552:break
 for d,n in enumerate([3072,65536,247040]):
  ids=head+body[:n-len(head)-len(tail)]+tail
  codes=[]
  for key,p in zip('ABCDEFG',[1,10,25,50,75,90,99]):
   code='XZ-'+str(rng.randrange(100000,999999))
   codes.append(code)
   fact=t.encode(f'\nDesignated key {key} has exact code {code}.\n')
   start=max(len(head),min(n*p//100,n-len(tail)-len(fact)))
   ids[start:start+len(fact)]=fact
  assert len(ids)==n and ids[-len(tail):]==tail and ids[:len(head)]==head and len(set(codes))==7
  Path(f'inputs/{d}-{i}.json').write_text(json.dumps([codes,ids]))
print('prepared 12 exact prompts')
