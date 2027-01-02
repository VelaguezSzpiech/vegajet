# per phase of wave: segments between barriers (active time), and barrier wait
import re,sys
R=[l.split()[:4] for l in open(sys.argv[1]) if l[:2]=='0 ']
R=[(int(b,16),float(c),float(d)) for a,b,c,d in R]
bar=set()
on=0
for l in open(sys.argv[2]):
    m=re.match(r'^[0-9a-f]+ <(\S+)>:',l)
    if m: on=m[1]==sys.argv[3]
    m=re.search(r'^\s+(\S.*?)\s+// ([0-9A-F]+):',l)
    if on and m and 's_barrier' in m[1]: bar.add(int(m[2],16)+4)
seg=[];st=R[0][1];pe=R[0][2]
for a,s,e in R[1:]:
    if a in bar: seg.append((round(pe-st),round(s-pe),hex(a))); st=s
    pe=e
print('segments',len(seg)); 
for x in seg[200:224]: print(x)
A=seg[8:-8]; print('even: active',sum(x[0] for x in A[::2])/len(A[::2]),'wait',sum(x[1] for x in A[::2])/len(A[::2]),'odd: active',sum(x[0] for x in A[1::2])/len(A[1::2]),'wait',sum(x[1] for x in A[1::2])/len(A[1::2]))
