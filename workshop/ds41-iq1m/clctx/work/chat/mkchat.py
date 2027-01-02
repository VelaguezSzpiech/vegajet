# mkchat.py: messages of two chats for iq --chat (VJ_CHAT): name, number of words, word ids. Public texts from this PC only (arXiv papers, GPL-3). Format as prompts_c2_staging.txt.
import html,re
from pathlib import Path
from tokenizers import Tokenizer
T=Tokenizer.from_file('$MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json'); enc=lambda s:T.encode(s,add_special_tokens=False).ids; OUT=Path(__file__).parent/'messages.txt'
U,A='<｜User｜>','<｜Assistant｜></think>'; B='<｜begin▁of▁sentence｜>'
for s in (U,'<｜Assistant｜>',B,'</think>'): assert len(enc(s))==1,s
def paper(f):
    s=html.unescape(Path('/srv/dev-bulk/ref/papers/'+f).read_text(errors='replace')); s=s[[m.start() for m in re.finditer(r'\n ?1 Introduction',s)][0]:]; s=re.sub(r'[ \t\xa0\u2009]+',' ',s); out=[]
    for l in s.split('\n'):
        l=l.strip()
        if len(l.split())>=9 and '\\' not in l and sum(c.isalpha() or c==' ' for c in l)>0.88*len(l) and l[-1] in '.:;' and l not in out: out.append(l)
    return enc('\n'.join(out))
d1,d2,d3=(paper(f) for f in ('dloop_2610.07659_full.txt','slimspec_2605.10453_full.txt','evict_2605.00342_full.txt'))
def msg(first,head,doc,ask,total):
    a=enc((B if first else '')+U+head); z=enc(ask+A); body=doc[:total-len(a)-len(z)]; assert len(body)==total-len(a)-len(z) or not doc,(len(doc),total); return a+body+z
short=lambda s:enc(U+s+A)
M={
 'a1':msg(True,'Here is the beginning of a paper.\n\n',d1,'\n\nSummarise in your own words, in continuous prose, what the authors propose and why.',1200),
 'a2':msg(False,'Here is a paragraph of another paper.\n\n',d2,'\n\nHow does this idea differ from the first paper? Explain it in prose.',300),
 'a3':short('Now write a short Python function that keeps the last n rows of a stream in a ring buffer, with a docstring and one example.'),
 'b1':msg(True,'Read this part of a paper.\n\n',d3,'\n\nWhat problem is solved here, and how? Answer in prose.',2900),
 'b2':msg(False,'Here is a second paper.\n\n',d2[400:],'\n\nCompare both papers: what do they have in common, and where do they disagree?',1300),
 'b3':short('Which of the two would you try first on a machine with three graphics cards, and why?'),
}
with OUT.open('w') as o:
    for n,v in M.items(): assert all(0<=t<129280 for t in v); o.write(f"{n} {len(v)} {' '.join(map(str,v))}\n"); print(n,len(v),repr(T.decode(v[:18],skip_special_tokens=False)),'...',repr(T.decode(v[-22:],skip_special_tokens=False)))
