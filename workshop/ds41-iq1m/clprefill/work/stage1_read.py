"""stage1_read.py LOG | test   the reading rule in the head of stage1.sh, as a program; written before the run"""
import re,sys,statistics as st
BUNDLE=('380fa','384','1fe'); PLAIN=('0','0','0')
def read(T):
    run={}; same={}; wall={}; order=None; out=[]; ok=True
    for l in T.splitlines():
        m=re.search(r'MEASURED ced arm=(\d) set=(\w+) replay=(\d+) dot8=(\w+) n=(\d+) .*round=(\d+) wall=([\d.]+)',l)
        if m:
            a,n,r=int(m[1]),int(m[5]),int(m[6]); order=(n,a)
            if r==0: run[n,a]=(m[2],m[3],m[4])
            elif n==1200: wall.setdefault(a,[]).append(float(m[7]))
        m=re.search(r'MEASURED ced \S+ arm=(\d) .*following steps identical to arm=(\d)',l)
        if m and order==(order[0],int(m[1])): same[order]=int(m[2])
    for n,want,ref in ((1200,BUNDLE,1),(4096,BUNDLE,1),(4097,PLAIN,0)):
        g=run.get((n,2))==want and same.get((n,2))==ref and run.get((n,0))==PLAIN; ok&=g; out.append(f'{n} tokens: default ran as {run.get((n,2))}, identical to arm {same.get((n,2))}; wanted {want} and arm {ref}: '+('PASS' if g else 'FAIL'))
        g=run.get((n,3))==('fa','384','1fe') and same.get((n,3))==1; ok&=g; out.append(f'{n} tokens: without the three exact switches identical to arm {same.get((n,3))}, wanted 1: '+('PASS' if g else 'FAIL'))
    bad=[l[:200] for l in T.splitlines() if re.search(r'FAULT|FAIL|had no effect|rows differ|refused|stopped',l)]
    if sum('is the default of the engine' in l for l in T.splitlines())<3: bad.append('the default of the engine was not called at all three lengths')
    for a,v in sorted(wall.items()): out.append(f'arm {a}: MEASURED 1,200 tokens {st.median(v):.1f} ms = {1.2e6/st.median(v):.0f} tok/s ({len(v)} rounds)')
    return ok and not bad,out+bad[:5]
def test():
    def log(d=BUNDLE,far=PLAIN,s=1,s3=1):
        t=''
        for n in (1200,4096,4097):
            q=far if n==4097 else d
            for a,(x,to) in enumerate(((PLAIN,None),(BUNDLE,None),(q,0 if q==PLAIN else s),(('fa','384','1fe'),s3))):
                if a==2: t+='MEASURED ced arm=2 is the default of the engine\n'
                t+=f'MEASURED ced arm={a} set={x[0]} replay={x[1]} dot8={x[2]} n={n} tiles=1 round=0 wall=1000.00 ms\n'
                if to is not None: t+=f'MEASURED ced a+b arm={a} set={x[0]} replay={x[1]}: last logits and 64 following steps identical to arm={to}\n'
        return t
    assert read(log())[0]; assert not read(log(far=BUNDLE))[0]; assert not read(log(d=PLAIN))[0]; assert not read(log(s3=0))[0]; assert not read(log(s=0))[0]; assert not read('')[0]
    assert not read(log().replace('identical to arm=1','',1))[0]; assert not read(log()+'a switch had no effect')[0]; assert not read(log().replace('is the default of the engine','',1))[0]; print('reader test PASS')
if __name__=='__main__':
    if sys.argv[1:]==['test']: test(); sys.exit()
    ok,out=read(open(sys.argv[1],errors='replace').read()); print(*out,sep='\n'); print('STAGE1','PASS' if ok else 'FAIL'); sys.exit(not ok)
