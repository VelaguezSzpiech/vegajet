# mkin.py: long text and needle inputs (token ids + exact Engram rows). Public texts from this PC only.
import gzip,random,re,struct,sys
from pathlib import Path
sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/main/src/tools')
import torch
from tokenizers import Tokenizer
from ram_t1_weights import features,hashes
T=Tokenizer.from_file('$MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json'); ENG=Path('$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214')
TAB=Path('/srv/dev/projects/ds41-iq1m/main/src/tests/data/engram_hash_tables.bin'); OUT=Path('in'); K=8
enc=lambda s:T.encode(s,add_special_tokens=False).ids
def export(name,ids):
    p=OUT/(name+'.in'); h=hashes(ids,TAB); f=torch.stack([features(ENG,h,l) for l in (1,14)]); assert torch.isfinite(f).all()
    with p.open('wb') as o: o.write(struct.pack('<II',0x31415456,len(ids))); o.write(struct.pack('<%di'%len(ids),*ids)); o.write(f.numpy().tobytes())
    print(name,len(ids),flush=True)
def text(f):
    b=gzip.open(f).read() if str(f).endswith('.gz') else Path(f).read_bytes(); s=b.decode('utf-8','replace')
    return re.sub(r'\\f[BIRP]|\\-|\\&','',re.sub(r'(?m)^\.\S*','',s)) if '/man/' in str(f) else s
hay='\n\n'.join(text(f) for f in ['/usr/share/common-licenses/GPL-3','/usr/share/common-licenses/Apache-2.0','/usr/share/man/man1/tar.1.gz','/usr/share/man/man7/regex.7.gz','/usr/share/man/man1/bash.1.gz'] if Path(f).exists())
base=enc(hay); print('haystack',len(base)); assert len(base)>9000
if sys.argv[1]=='long': export('long8k',base[:8192])
else:
    rng=random.Random(41); W='amber falcon river copper meadow lantern harbor violet cedar granite silver orchid'.split()
    for n in (4096,8192):
        for depth in (10,50,90):
            while True:
                a=' '+' '.join([rng.choice(W),rng.choice(W),str(rng.randrange(100,999)),rng.choice(W)])+'.'; ans=enc(a)
                if len(ans)==K: break
            needle=enc('\n\nNote: the access phrase of the northern warehouse is'+a+'\n\n'); q=enc('\n\nQuestion: What is the access phrase of the northern warehouse?\nAnswer: The access phrase of the northern warehouse is')
            m=n-len(needle)-len(q)-len(ans); at=m*depth//100; export(f'needle{n//1024}k-{depth}',base[:at]+needle+base[at:m]+q+ans)
