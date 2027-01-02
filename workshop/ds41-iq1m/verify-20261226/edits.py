# edits.py : best case for suffix drafting, a model that rewrites a file with a small edit. History = the old file, output = the new file (real commits of the engine repository).
# Tokens: BPE rebuilt from the model pack's own vocabulary. Step cost: MEASURED 1M step per row count (1..6); 7..12 rows EXTRAPOLATED at +4.4 ms per row (the 1..6 slope).
import sys,glob,struct,subprocess,collections
from tokenizers import Tokenizer,models,pre_tokenizers
f='/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf'
h=open(f,'rb'); h.read(8); nt,nk=struct.unpack('<QQ',h.read(16)); s=lambda:h.read(struct.unpack('<Q',h.read(8))[0])
SZ={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}; A={}
for _ in range(nk):
    k=s(); t,=struct.unpack('<I',h.read(4))
    if t==8: s()
    elif t==9:
        et,n=struct.unpack('<IQ',h.read(12))
        if et==8:
            x=[s() for _ in range(n)]
            if k in (b'tokenizer.ggml.tokens',b'tokenizer.ggml.merges'): A[k]=[y.decode('utf8','replace') for y in x]
        else: h.seek(SZ[et]*n,1)
    else: h.read(SZ[t])
vocab={t:i for i,t in enumerate(A[b'tokenizer.ggml.tokens'])}; merges=[tuple(m.split(' ',1)) for m in A[b'tokenizer.ggml.merges']]
tk=Tokenizer(models.BPE(vocab=vocab,merges=[m for m in merges if m[0] in vocab and m[1] in vocab])); tk.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
enc=lambda t:tk.encode(t,add_special_tokens=False).ids
R='/srv/dev/projects/ds41-iq1m/main/work/staging'
git=lambda *a:subprocess.run(['git','-C',R]+list(a),capture_output=True,text=True,errors='replace').stdout
pairs=[]
for c in git('log','--no-merges','--format=%H','-400').split():
    for l in git('show','--numstat','--format=',c).split('\n'):
        p=l.split('\t')
        if len(p)==3 and p[0].isdigit() and p[1].isdigit() and p[2].endswith(('.hpp','.cpp','.py','.hip')) and 3<=int(p[0])+int(p[1])<=80:
            old=git('show',c+'^:'+p[2]); new=git('show',c+':'+p[2])
            if 2000<len(new)<30000 and old: pairs.append((old,new)); break
    if len(pairs)>=40: break
MS={1:14.72,2:20.70,3:24.25,4:28.43,5:32.70,6:37.30}
cost=lambda rows:MS[rows] if rows<=6 else MS[6]+4.4*(rows-6)
def sim(old,new,W,NMIN,NMAX=16):
    seq=old+new; idx={}; done=0; p=len(old); ms=0; steps=0
    while p<len(seq):
        while done<p-1:
            for n in range(NMIN,NMAX+1):
                if done-n+1>=0: idx[tuple(seq[done-n+1:done+1])]=done
            done+=1
        prop=[]
        for n in range(NMAX,NMIN-1,-1):
            j=idx.get(tuple(seq[p-n:p]))
            if j is not None: prop=seq[j+1:j+W]; break
        prop=prop[:len(seq)-p]
        a=0
        while a<len(prop) and p+a<len(seq)-1 and seq[p+a]==prop[a]: a+=1
        ms+=cost(1+len(prop)); steps+=1; p+=a+1
    return len(new),steps,ms
P=[(enc(o),enc(n)) for o,n in pairs]
print('edit pairs',len(P),'output tokens',sum(len(n) for _,n in P))
print('plain decoding: %.1f tok/s'%(1000/MS[1]))
for W in (6,12):
    for NMIN in (2,4,8):
        w=s_=m=0
        for o,n in P:
            a,b,c=sim(o,n,W,NMIN); w+=a; s_+=b; m+=c
        print('W=%-2d min match %d: %.2f words a step, %.1f tok/s'%(W,NMIN,w/s_,1000*w/m))
