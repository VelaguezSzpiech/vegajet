#!/usr/bin/env python3
# Parity gate for the many-row step, input: a log made with VJ_IQ_LAYER_DUMP=1 (WINF/WIN1/FLOWL/M1L lines).
# PASS = until the first flipped 8-bit value that a row can see (its own or an earlier row's window entry) every
# router weight agrees to 5e-6, and each row's own first flip is one neighbouring code (true rounding), at most 2 values, or at most 32 (of 512) when an earlier row had already flipped in an earlier layer.   usage: parity.py LOG [POS]
import re,sys,collections
P=int(sys.argv[2]) if len(sys.argv)>2 else 16
F={};M=collections.defaultdict(list);FL={};ML=[];cur=None
for x in open(sys.argv[1],errors='replace'):
    a=re.match(r'WINF (\d+) r(\d+) n(\d+) p(\d+) ([0-9a-f]+)',x)
    if a:
        if int(a[4])==P: F[int(a[3]),int(a[2]),int(a[1])]=bytes.fromhex(a[5])
        continue
    a=re.match(r'WIN1 (\d+) p(\d+) ([0-9a-f]+)',x)
    if a: M[int(a[2]),int(a[1])].append(bytes.fromhex(a[3])); lastp=int(a[2]); continue
    a=re.match(r'FLOWL (\d+) r(\d+) n(\d+) p(\d+) (.*)',x)
    if a:
        if int(a[4])==P: FL[int(a[3]),int(a[2]),int(a[1])]=a[5]
        continue
    a=re.match(r'M1L (\d+) (.*)',x)
    if a:
        if a[1]=='0': cur={'p':lastp}; ML.append(cur)
        cur[int(a[1])]=a[2]
D=lambda s:{int(i.split(':')[0]):float(i.split(':')[1]) for i in s.split() if ':' in i}
def code(b): return -(b&127) if b&128 else b&127      # sign and magnitude, neighbouring codes differ by 1
bad=0;own={}
for n,r in sorted({k[:2] for k in F}):
    best=None
    refs=[(w,{}) for w in range(len(M[P+r,0]))]
    for w,_ in refs:
        first=None;pre=0.;steps=[]
        m=[d for d in ML if d['p']==P+r]
        if w>=len(m): continue
        for l in range(40):
            v=F.get((n,r,l)); u=M[P+r,l]
            if v is None or w>=len(u): continue
            if first is None and v!=u[w]:
                first=l; steps=[(code(a)-code(b)) for a,b in zip(v[:512],u[w][:512]) if a!=b]; sc=v[512:]!=u[w][512:]
                break
            if l>=min([own[n,q] for q in range(r)]+[99]): continue
            a,b=D(FL[n,r,l]),D(m[w][l]); pre=max([pre]+[abs(a[i]-b[i])/abs(b[i]) if i in b else 9 for i in a])
        c=(first if first is not None else 40,pre,steps,first is not None and sc)
        if best is None or c[0]>best[0]: best=c
    f,pre,st,sc=best; own[n,r]=f; seen=min(own[n,q] for q in range(r+1)); ok=pre<=5e-6 and not sc and all(abs(s)<=1 for s in st) and len(st)<=(32 if seen<f else 2); bad+=not ok
    print(f'rows={n} row={r}: router weights before the first visible flip (layer {seen}) {pre:.1e}, own first flip layer {f if f<40 else "none"}, code steps {st}{" SCALE" if sc else ""} {"PASS" if ok else "FAIL"}')
# Part 2, late faults (a wrong step after the first flip): same experts in at least 38 of 40 layers and logits within 5e-2.
for n,r in sorted({k[:2] for k in F}):
    m=[d for d in ML if d['p']==P+r]; h=max((sum(l in d and (n,r,l) in FL and set(D(FL[n,r,l]))==set(D(d[l])) for l in range(40)) for d in m),default=0)
    if h<38: bad+=1; print(f'rows={n} row={r}: same experts in only {h} of 40 layers FAIL')
logit=[(int(a),int(b),float(c)) for a,b,c in re.findall(r'MEASURED row m=(\d+) row=(\d+) relL2=(\S+)',open(sys.argv[1],errors='replace').read())]
if not logit: bad+=1; print('no logit lines in the log FAIL')
for n,r,e in logit:
    if not e<=5e-2: bad+=1; print(f'rows={n} row={r}: logits relL2 {e:.1e} FAIL')
print('largest logit relL2',max([e for *_,e in logit] or [9]))
print('PARITY','FAIL' if bad else 'PASS'); sys.exit(bool(bad))
