"""CPU arithmetic cross-check of the reconstructed plan, not a simulator."""
from collections import Counter
from pathlib import Path
import sqlite3, re
root=Path(__file__).resolve().parent.parent
pool={2,8,14,20}; idx=pool|{24,28,32,36}; en={1,14}
c=Counter(hc_pre=1,head=1); trunk=dual=woa=k7=prep=0
for l in range(40):
    c.update('hc_pre_fused rms_quant_pair csa_rope_ring_fused csa_attn hc_boundary_fused router_logits router'.split())
    if l in pool: c.update('csa_pool quant_f32 rms_quant csa_fp4 csa_fp4'.split())
    if l in idx: c.update('csa_fp4 csa_score csa_select'.split())
    if l in en: c.update('engram_kv_gather engram'.split())
    trunk+=2+2*(l in idx)+2*(l in pool)+(l in pool-{20})+(l in en)
    prep+=1+(l in en);dual+=1;woa+=1;k7+=1
n=sum(c.values()); raw=n+trunk+dual+woa+2*k7; bat=trunk+prep+dual+2*woa+5*k7
print(c);print(raw,n,bat);assert (raw,n,bat)==(599,330,471)
short=n+bat+11*c['engram_kv_gather']+c['hc_boundary_fused']-c['router']+c['head']
log=next((root/'wave49a_m12_live').glob('*mri.log')).read_text()
assert '599 standalone launches -> 330 per-token steps, 471 M-token steps' in log
samples=[tuple(map(int,x)) for x in re.findall(r'pos=(\d+) M=12 route=verify max_d=(\d+)',log)]
print('W49A',samples);assert samples and all(d==short+40*(p+12>128) for p,d in samples)
con=sqlite3.connect((root/'rocprof_w51b_verify/verify_pmc_results.db').as_uri()+'?immutable=1',uri=True)
for row in con.execute("select name,count(*),round(avg(duration)/1000,3),max(vgpr_count) from kernels where name like 'vj_verify_pmc_%12' group by name"):print(row)
