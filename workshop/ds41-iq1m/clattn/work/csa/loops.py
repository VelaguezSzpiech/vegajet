# loops.py FILE.s [MIN]: length of every backward loop by kind of instruction
import re, sys
L=[]
for l in open(sys.argv[1]):
    m=re.match(r'\s+(\S+)\s*(.*?)\s*// ([0-9A-F]{12}):',l)
    if m: L.append((int(m.group(3),16),m.group(1),l))
A={a:i for i,(a,_,_) in enumerate(L)}
for i,(a,op,l) in enumerate(L):
    if 'branch' in op:
        t=re.search(r'<\S+\+0x([0-9a-f]+)>',l)
        t=int(t.group(1),16)+L[0][0] if t else None
        if t in A and t<a and i-A[t]>=int(sys.argv[2] if len(sys.argv)>2 else 100):
            c={}
            for _,o,_ in L[A[t]:i+1]:
                k='valu' if o[0]=='v' else 'lds' if o.startswith('ds') else 'mem' if o.startswith(('glo','buf')) else 'wait' if 'waitcnt' in o else 'nop' if 'nop' in o else 'salu'
                c[k]=c.get(k,0)+1
            print(hex(t),hex(a),i+1-A[t],c)
