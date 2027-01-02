#!/usr/bin/env python3
# Check a needle T1Input file and a FLOWTOP log: answer tokens = last K=8 ids; require flow greedy at N-9..N-2 equals ids N-8..N-1.
import struct,re,sys
def ids_of(p):
    with open(p,'rb') as f:
        magic,n=struct.unpack('<II',f.read(8)); assert magic==0x31415456
        return n,list(struct.unpack('<%di'%n,f.read(4*n)))
def top_of(log):
    d={}
    pat=re.compile(r'^FLOWTOP phase=(\S+) pos=(\d+) greedy=(\d+)$')
    for line in open(log,errors='ignore'):
        m=pat.match(line.rstrip())
        if m: d[(m[1],int(m[2]))]=int(m[3])
    return d
def main():
    inp,log=sys.argv[1],sys.argv[2]; phase=sys.argv[3] if len(sys.argv)>3 else 'single'; K=int(sys.argv[4]) if len(sys.argv)>4 else 8
    n,ids=ids_of(inp); top=top_of(log)
    if (phase,0) in top: pos0=0
    elif ('single',0) in top: phase='single'; pos0=0
    else: raise SystemExit('no FLOWTOP lines for phase '+phase)
    ans=ids[n-K:]
    pred=[top.get((phase,n-K-1+i),-1) for i in range(K)]
    ok=sum(p==a for p,a in zip(pred,ans))
    print(f'{inp}: n={n} answer_tokens={ans}')
    print(f'{log}: phase={phase} greedy={pred} match={ok}/{K} {"PASS" if ok==K else "FAIL"}')
    # also first wrong position
    for i,(p,a) in enumerate(zip(pred,ans)):
        if p!=a: print(f'  first mismatch at answer token {i}: pred {p} expected {a}'); break
if __name__=='__main__': main()
