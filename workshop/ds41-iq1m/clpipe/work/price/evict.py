# evict.py OUT BYTES_PER_CARD: S302 without the experts with the fewest uses in the recorded texts (counts and sizes of cldense's memcost.py / accept), until every card has that much more room
import sys
src=open('/srv/dev/projects/ds41-iq1m/accept/work/study_ram_experts.py').read(); exec(src[:src.index('# Load current S315_draft240GiB.place')])
bal=counts_from_traces([TR[k] for k in ('fit-prose','fit-code','maths','thinking','german','tool-calls')])
P=ROOT/'iq1s/work/place/S302.place'; hot=load_place(P); need=int(sys.argv[2]); free=0; out=[]
for k in sorted(hot,key=lambda k:(bal[k]/SZ[k[0]],k)):
    if free>=need: break
    out.append(k); free+=SZ[k[0]]//3
gone=set(out)
with open(sys.argv[1],'w') as f:
    for l in open(P):
        a,b,s,h=l.split(); f.write(f"{a} {b} {s} {'0' if (int(a),int(b)) in gone else h}\n")
print(len(hot),'->',len(hot)-len(out),'experts, evicted',len(out),'freed per card',free,'uses of them in the recorded texts',sum(bal[k] for k in out),'of',sum(bal.values()))
for m in (1,6):
    for t in ('test-prose','test-code'):
        a,b=(eval_trace(TR[t],h,slots=int(sys.argv[3]),m=m) for h in (hot,hot-gone)); print(t,'m',m,'misses per step',round(a['exposed'],3),'->',round(b['exposed'],3),'ms',round(a['meas_ms'],3),'->',round(b['meas_ms'],3))
