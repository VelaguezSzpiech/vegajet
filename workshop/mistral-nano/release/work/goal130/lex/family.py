"""Generate draft-only maps from the tokenizer and the local distribution dictionary. No prompts or labels."""
from pathlib import Path
import sys,os,re
from collections import Counter
sys.path.insert(0,os.environ['T'])
from nano import Tekken,TOKENIZER
root=Path(__file__).absolute().parent
tok=Tekken(TOKENIZER);d=tok.by_id
en=set(x.strip().lower().encode() for x in Path('/usr/share/dict/american-english').read_text().splitlines() if x.strip().isalpha())
def rank(t,mode):
 if t<1256:return 0,t
 v=d.get(t,b'')
 part=v.strip()
 word=part.lower()
 alpha=part.isalpha()
 if mode=='rank':return 1,t
 if mode=='ascii':return 1 if v.isascii() else 2,t
 if mode=='latin':
  return 1 if t<8192 or alpha else 2 if v.isascii() else 3,t
 if mode=='english':
  if t<16384 or word in en:return 1,t
  if alpha:return 2,t
  return 3,t
 if mode=='mixed':
  if t<32768 or word in en and (v.startswith(b' ') or t<131072):return 1,t
  return 2 if alpha else 3,t
 if mode=='prose':
  if t<8192 or word in en and (part.islower() or part.istitle()):return 1,t
  return (2,t*(1 if alpha and v.startswith(b' ') and part.islower() else 1.4 if alpha else 5))
 raise ValueError(mode)
for mode in ('rank','ascii','latin','english','mixed','prose'):
 ids=sorted(sorted(range(262144),key=lambda i:rank(i,mode))[:65536])
 assert len(set(ids))==65536 and ids[:1000]==list(range(1000))
 (root/(mode+'.ids')).write_text(''.join(f'{i}\n' for i in ids))
