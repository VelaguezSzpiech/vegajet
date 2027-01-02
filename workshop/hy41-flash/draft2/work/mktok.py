import struct, json, re, sys
M='/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf'
G='/srv/dev/projects/hy41-flash/ref/work/golden'
f=open(M,'rb')
def r(fmt): return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
def rs(): return f.read(r('Q')).decode('utf-8','replace')
SZ={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(t):
    if t==8: return rs()
    if t==9:
        et=r('I'); n=r('Q'); return [val(et) for _ in range(n)]
    return r(SZ[t])
assert f.read(4)==b'GGUF'; r('I'); r('Q'); n=r('Q'); kv={}
for _ in range(n):
    k=rs(); t=r('I'); kv[k]=val(t)
    if 'tokenizer.ggml.tokens' in kv and 'tokenizer.ggml.merges' in kv: break
tok={s:i for i,s in enumerate(kv['tokenizer.ggml.tokens'])}
rank={tuple(m.split(' ')):i for i,m in enumerate(kv['tokenizer.ggml.merges'])}
bs=list(range(33,127))+list(range(161,173))+list(range(174,256)); cs=bs[:]; n=0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256+n); n+=1
b2u={b:chr(c) for b,c in zip(bs,cs)}
pat=re.compile(r"'(?:s|t|re|ve|m|ll|d)|[^\r\n\w]?[^\W\d_]+|\d{1,3}| ?[^\s\w]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
def bpe(w):
    p=list(w)
    while len(p)>1:
        best=min(range(len(p)-1),key=lambda i:rank.get((p[i],p[i+1]),1e12))
        if (p[best],p[best+1]) not in rank: break
        p[best:best+2]=[p[best]+p[best+1]]
    return [tok[x] for x in p]
def enc(s):
    out=[]
    for m in pat.findall(s): out+=bpe(''.join(b2u[b] for b in m.encode()))
    return out
if __name__=='__main__':
    for l in open(G+'/golden_tokens.jsonl'):
        j=json.loads(l); a=enc(j['text']); print(a==j['ids'], repr(j['text'][:40]))
    P={json.loads(l)['name']:json.loads(l) for l in open(G+'/golden_prompts.jsonl')}
    base=P['basic_no_think']; print(base['prompt'], base['ids'])
