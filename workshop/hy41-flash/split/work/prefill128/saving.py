# saving in us a token: card time of today's launches at 128 rows x (1 - new / today) in the simulator, same memory rate on both sides
import re,sys
C=dict(qa_gate=189,kv_a=79,out=170,q_b=69,v_b=50,rd_sh=88,router=113,sh_down=40,routed_up=72)      # MEASURED (rank.py)
old={};new={}
for f in sys.argv[1:]:
    for l in open(f):
        if m:=re.match(r'(\w+)\s+base\s.*? us\s+([\d.]+) at',l): old[m[1]]=float(m[2])
        if m:=re.match(r'j2 (\S+)\s+waves\s+\d+ us\s+([\d.]+)',l): new[tuple(p.split(':')[0] for p in m[1].split('+'))]=float(m[2])
        if m:=re.match(r'(q_b|v_b)\s+e1 .*? us\s+([\d.]+) at',l): new[(m[1],)]=min(float(m[2]),new.get((m[1],),1e9))
T=0
new.pop(('router',),None)      # counted in the joined launch
for k,v in new.items():
    if all(x in old for x in k): o=sum(old[x] for x in k); c=sum(C[x] for x in k); T+=c*(1-v/o); print(f'{"+".join(k):18} card {c:4} us a token, simulated {o:6.1f} -> {v:6.1f} ({v/o-1:+.1%}), saves {c*(1-v/o):5.1f}')
print(f'total {T:.0f} us a token = {T/2659:.1%} of 2659, {1e6/2659:.0f} -> {1e6/(2659-T):.0f} tok/s')
