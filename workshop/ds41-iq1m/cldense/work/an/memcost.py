"""What the card memory of the r64 copy costs in RAM experts, on held-out recorded routes (functions and miss costs of lane accept)."""
import re
src=open('/srv/dev/projects/ds41-iq1m/accept/work/study_ram_experts.py').read()
cut=src.index('# Load current S315_draft240GiB.place'); exec(src[:cut])
bal=counts_from_traces([TR[k] for k in ('fit-prose','fit-code','maths','thinking','german','tool-calls')])
caps={'31.5 GiB, no copy':3*1.3630e9+3*27.7983e9*0+0}
full=sum(SZ[l] for l,_ in load_place(ROOT/'iq1s/work/place/S302.place'))
print('S302 bytes',full/1e9)
draft=79.83e9
# bytes of the copies summed over cards, but the expert split needs the same room on every card: three times the fullest card
need={'none':0,'q_b':3*.4326e9,'q_b+o_b':3*.8651e9,'q_b+o_a+o_b':3*1.2112e9,'all+head':3*1.3629e9}
for name,cap in (('no draft model, 31.5 GiB',full+3*1.3958e9),('with draft model (S315_draft cap)',draft)):
    print(name,cap/1e9)
    for t in ('test-prose','test-code'):
        r0=None
        for n,b in need.items():
            pl=build_place(bal,cap-b); a=[eval_trace(TR[t],pl,slots=36,m=m) for m in (1,6)]
            if r0 is None: r0=a
            print(f"  {t:11} {n:12} experts {len(pl)}  miss1 {a[0]['exposed']:.2f}  miss6 {a[1]['exposed']:.2f}  cost us one row {1000*(a[0]['meas_ms']-r0[0]['meas_ms']):+.0f}  six rows {1000*(a[1]['meas_ms']-r0[1]['meas_ms']):+.0f}")
