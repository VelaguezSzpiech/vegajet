# tok.py encode FILE.txt... | decode "ids": tokenizer from the GGUF's own vocabulary and merges (byte-level BPE, Qwen pre-tokenizer)
import re,sys,os,pickle,functools
sys.path.insert(0,'$HOME/src/llama.cpp-qwen4/gguf-py')
C='/srv/dev/projects/qwen4-race/fused/work/look/vocab.pkl'
if not os.path.exists(C):
    from gguf import GGUFReader
    r=GGUFReader('/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf')
    g=lambda k:[bytes(r.fields[k].parts[i]).decode() for i in r.fields[k].data]
    pre=bytes(r.fields['tokenizer.ggml.pre'].parts[-1]).decode()
    pickle.dump((g('tokenizer.ggml.tokens'),g('tokenizer.ggml.merges'),pre),open(C,'wb'))
toks,merges,pre=pickle.load(open(C,'rb'))
R=re
bs=list(range(33,127))+list(range(161,173))+list(range(174,256)); cs=bs[:]; n=0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256+n); n+=1
b2u=dict(zip(bs,map(chr,cs))); u2b={v:k for k,v in b2u.items()}
vid={t:i for i,t in enumerate(toks)}; rank={tuple(m.split(' ')):i for i,m in enumerate(merges)}
P=r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|(?:[^\r\n\w]|_)?[^\W\d_]+|\d| ?(?:[^\s\w]|_)+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
@functools.lru_cache(None)
def bpe(w):
    p=[b2u[b] for b in w.encode()]
    while len(p)>1:
        k=min(range(len(p)-1),key=lambda i:rank.get((p[i],p[i+1]),1<<30))
        if (p[k],p[k+1]) not in rank: break
        p[k:k+2]=[p[k]+p[k+1]]
    return [vid[x] for x in p]
def enc(s):
    o=[]
    for part in re.split(r'(<\|im_start\|>|<\|im_end\|>|<think>|</think>)',s):
        if part in vid and part.startswith('<') and part.endswith('>') and part: o.append(vid[part])
        else:
            for w in R.findall(P,part): o+=bpe(w)
    return o
def dec(ids): return b''.join(bytes(u2b[c] for c in toks[i]) if all(c in u2b for c in toks[i]) else toks[i].encode() for i in ids).decode(errors='replace')
if sys.argv[1]=='encode':
    for f in sys.argv[2:]:
        s=open(f).read(); i=enc(s); assert dec(i)==s; open(f.replace('.txt','.ids'),'w').write(' '.join(map(str,i))+'\n'); print(f,len(i),pre)
else: print(dec(list(map(int,sys.argv[2].split()))))
