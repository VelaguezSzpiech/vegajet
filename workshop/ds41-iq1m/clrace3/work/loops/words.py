"""words.py LOG... | --test : repeats per pass from the lines SPEC WORDS (measure of clprefill/work/drafttrain/repeats.py: share of 8-word pieces that stood before inside the written words), whole and by thirds,
and the drafted speed with and without the steps that wrote repeats (DERIVED from SPEC STEP). RULE fixed before any run: plain pass at 10 % or more = LOOP, the place is replaced; under 10 % = keep. Speed plays no part."""
import re,sys
N=8; LIMIT=0.10
def marks(w): # marks[i]: the last 8 words up to and including word i stood before
    seen=set(); m=[False]*len(w)
    for i in range(N,len(w)+1): k=tuple(w[i-N:i]); m[i-1]=k in seen; seen.add(k)
    return m
def share(w): # as repeats.py counts it: pieces ending before the last word
    m=marks(w[:-1]); return sum(m)/max(1,len(w)-N)
def read(text):
    steps={}; cur=None; out=[]
    for l in text.splitlines():
        if m:=re.match(r'SPEC STEP (\S+) (\S+) s=(\d+) rows=(\d+) keep=(\d+) wall=([\d.]+)ms',l):
            k=(m[1],m[2]); 
            if m[3]=='1': steps[k]=[]
            steps.setdefault(k,[]).append((int(m[5]),float(m[6])))
        elif m:=re.match(r'SPEC WORDS (\S+) (\S+) n=(\d+)((?: \d+)*)$',l):
            w=[int(x) for x in m[4].split()]; s=steps.get((m[1],m[2]),[]); ok=len(w)==int(m[3]) and sum(k for k,_ in s)==len(w)-1; out.append((m[1],m[2],w,s,ok))
    return out
def split(w,s): # a step counts as repeat if more than half of its words are marked
    m=marks(w); at=1; a=[[0,0,0.],[0,0,0.]]
    for k,ms in s: r=2*sum(m[at:at+k])>k; at+=k; q=a[r]; q[0]+=1; q[1]+=k; q[2]+=ms
    return a
def show(name,text):
    P=read(text); bad=0
    if not P: print(name,'no line SPEC WORDS'); return 1
    for arm,place,w,s,ok in P:
        if not ok: print(f'{place} {arm}: words and steps do not fit, NOT READ'); bad=1; continue
        m=marks(w); n=len(w); t=[sum(m[i*n//3:(i+1)*n//3])/max(1,(i+1)*n//3-i*n//3) for i in range(3)]; r=share(w); plain=arm=='plain'; line=f"MEASURED {place:15s} {arm:20s} n={n} repeats {100*r:3.0f} % thirds {' '.join(f'{100*x:3.0f}' for x in t)} %"
        if plain: line+='  -> '+('LOOP, replace' if r>=LIMIT else 'keep')
        else:
            (c0,k0,ms0),(c1,k1,ms1)=split(w,s); f=lambda c,k,ms:f'{k/c:.2f} words/step {1000*k/ms:.1f} tok/s' if c else 'none'
            line+=f"  | DERIVED all steps {f(c0+c1,k0+k1,ms0+ms1)}; without repeats {f(c0,k0,ms0)}; repeats {f(c1,k1,ms1)}"
        print(line)
    return bad
def test():
    a=list(range(100,292)); assert share(a)==0 and split(a,[(1,10.)]*191)[1][0]==0
    b=a[:64]+[7,8,9,10,11,12,13,14,15]*20; b=b[:192]; exec(open('/srv/dev/projects/ds41-iq1m/clprefill/work/drafttrain/repeats.py').read().split('def loop')[1].join(['def loop','']).split('\nfor ')[0],g:={}); assert abs(g['loop'](b)-share(b))<1e-12 and share(b)>.5
    s=[(1,10.)]*80+[(6,30.)]*18+[(3,20.)]; q=split(b,s); assert sum(x[1] for x in q)==191 and q[1][1]>100 and q[0][0]>=70
    w=lambda arm,ids,s:''.join(f'SPEC STEP {arm} t@1 s={i+1} rows=1 keep={k} wall={m:.2f}ms target=1ms\n' for i,(k,m) in enumerate(s))+f'SPEC WORDS {arm} t@1 n={len(ids)} '+' '.join(map(str,ids))+'\n'
    P=read(w('plain',a,[(1,14.)]*191)+w('d',b,s)); assert [x[4] for x in P]==[True,True] and P[1][2]==b; assert not read(w('d',b,s[:-1]))[0][4]; print('words.py: own test PASS')
if __name__=='__main__':
    if sys.argv[1:]==['--test']: test()
    else: sys.exit(max(show(f,open(f,errors='replace').read()) for f in sys.argv[1:]))
