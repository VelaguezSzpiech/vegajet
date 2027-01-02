# mkquality.py: texts of the bundle comparison (quality.txt) and messages of the long chat (long.txt). None of the texts was used in qual1 to qual5 or in the chat runs, except the papers behind
# a1, a2. Fixed before any run. Sources: Project Gutenberg (/srv/dev-bulk/datasets/ds41-iq1m-clctx/pg), files of installed packages, one arXiv paper.
# Every text: words of the prompt (1,200 or 2,400) + 80 that follow in the text. Start: a quarter of the way in, as in qual5 (clprefill/work/ced/mk16.py).
import gzip,re
from pathlib import Path
src=open(Path(__file__).parent/'mkchat.py').read(); exec(src[:src.index('M={')].replace('__file__',repr(str(Path(__file__).parent/'mkchat.py'))))
G='/srv/dev-bulk/datasets/ds41-iq1m-clctx/pg/'
def text(f):
    b=gzip.open(f).read() if f.endswith('.gz') else Path(f).read_bytes(); s=b.decode('utf-8','replace').replace('\r\n','\n').lstrip('\ufeff')
    if '/man/' in f: s=re.sub(r'\\f[BIRP]|\\-|\\&','',re.sub(r'(?m)^\.\S*','',s))
    a,z=re.search(r'\*\*\* START OF.*?\*\*\*',s),re.search(r'\*\*\* END OF',s); return s[a.end():z.start()] if a and z else s
def turns(s): # a play as a chat: the first speaker asks, whoever answers is the assistant
    t=[re.sub(r'\s+',' ',x).strip() for x in re.split(r'\n\s*\n',s)]; t=[re.sub(r'\[.*?\]|\(.*?\)|_','',m[2]).strip() for x in t if (m:=re.match(r'([A-Z][A-Za-z. ]{2,20}?)[.:]\s*(.+)',x))]; t=[x for x in t if len(x)>3]
    return ''.join((U if i%2==0 else A)+x for i,x in enumerate(t))
S=[('p-trial',1200,G+'7849.txt'),('g-schwestern',1200,G+'9327.txt'),('d-earnest',1200,G+'844.txt'),('c-asyncio',1200,'/usr/lib/python3.12/asyncio/base_events.py'),
   ('p-anne',2400,G+'45.txt'),('g-buddenbrooks',2400,G+'34811.txt'),('d-dollchat',2400,G+'2542.txt'),('c-getopt',2400,'/usr/share/perl/5.38.2/Getopt/Long.pm'),
   ('p-immensee',1200,G+'6650.txt'),('g-aptget',1200,'/usr/share/man/de/man8/apt-get.8.gz'),('d-minna',1200,G+'2663.txt'),('c-regex',1200,'/usr/include/c++/13/bits/regex_compiler.tcc'),
   ('p-paper',1200,'/srv/dev-bulk/ref/papers/acceptmoe_2608.02989_full.txt'),('g-faust',1200,G+'21000.txt'),('d-nathan',1200,G+'9186.txt'),('c-bpf',1200,'/usr/include/linux/bpf.h')]
with (Path(__file__).parent/'quality.txt').open('w') as o:
    for n,k,f in S:
        s=text(f); s=turns(s) if n=='d-dollchat' else s; ids=enc(s); at=len(ids)//4; v=enc(B)+ids[at:at+k+79]; assert len(v)==k+80 and all(0<=t<129280 for t in v),(n,len(ids)); o.write(f"{n} {len(v)} {' '.join(map(str,v))}\n"); print(n,k,len(ids),repr(T.decode(v[-110:-80],skip_special_tokens=False)))
L={'L1':msg(False,'Here is a paper that has nothing to do with the story above.\n\n',d1[1500:]+d3[3200:]+d2[2000:],'\n\nSummarise this part of the paper in continuous prose.',3700),
   'L2':msg(False,'Here is one more paragraph.\n\n',d2[400:],'\n\nWhat does it add to the paper before? Answer in prose.',500),
   'L3':short('Now write a short Python function that keeps the last n rows of a stream in a ring buffer, with a docstring and one example, and no other text.')}
old=(Path(__file__).parent/'messages.txt').read_text().splitlines()
with (Path(__file__).parent/'long.txt').open('w') as o:
    for l in old:
        if l.split()[0] in('a1','a2'): o.write(l+'\n')
    for n,v in L.items(): o.write(f"{n} {len(v)} {' '.join(map(str,v))}\n"); print(n,len(v))
