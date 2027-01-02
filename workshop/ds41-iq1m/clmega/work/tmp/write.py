import re
g=open('GOAL.md').read()
a=g.index('## Time budget per step, ms'); b=g.index('**Dense budget check (DERIVED')
new='''## Time budget per step, ms (targets ESTIMATE)
Renewed 02:55 by clmega on mega6. MEASURED packet trace clmega/work/traces/mega6-trace.{p16,p1200}.tsv, build f174b892, selection 0x6497ffe / 0x44b5ffe; the same state is in overnight/staging b66507d7 (switches off by default). DERIVED critical-path means of only those traced steps within 2 % of the untraced medians 10.520 / 12.350 / 29.048 / 33.849 ms: 4, 4, 2 and 3 of 8 steps (few, so blocks under 0.1 ms are noise). Reproduce: `python3 clmri/src/tools/vj_step_budget.py gate/math_engine/catalogs/critpath`. gate/critpath and DIAGNOSIS.md hold the same path. Old table: clmega/work/old/GOAL.before-mega6-table.md.

| part | 1 @16 | 1 @1200 | 1 target | 6 @16 | 6 @1200 | 6 target | owner |
|---|---:|---:|---:|---:|---:|---:|---|
| dense projections (mixpair included) | 4.392 | 4.126 | 2.0 | 9.873 | 9.793 | 4.3 | dsdense and dsmoe (race on one row), dsdense (six rows) |
| experts gate/up | 1.206 | 1.194 | 0.75 | 5.634 | 5.825 | 2.5 | clunlock |
| experts Down | 1.285 | 1.306 | 0.65 | 5.846 | 6.027 | 2.3 | clunlock |
| state: post_y, mix, prepare | 0.464 | 0.618 | 0.8 | 1.768 | 2.372 | 1.8 | flow |
| overlap (attention that hides the mix) | 0.071 | 0.113 | 0.3 | 0.801 | 3.659 | 1.0 | flow |
| host | 0.643 | 0.913 | 0.3 | 0.834 | 1.136 | 0.7 | flow |
| router, bf16 | 0.434 | 0.727 | 0.5 | 0.690 | 1.181 | 0.9 | flow |
| copies, publishing, waiting | 1.426 | 1.450 | 0.4 | 3.094 | 2.413 | 0.7 | flow |
| sparse attention, rest | 0.547 | 2.066 | 0.25 | 0.583 | 1.359 | 0.25 | flow |
| **sum** | **10.468** | **12.513** | **5.95** | **29.121** | **33.765** | **14.45** | |

Sparse attention with its overlap, all on card 0's path: six rows 1.3 ms at 16, **4.8 ms at 1,200** (csa_m6 beside state_mix 3.572, union, scores); one row 0.5 and 2.0 (csa_m1 1.587). It is the only block that grows with the context.
Card 0 holds the others up. Work / waiting for another card / idle in ms: one row @16 card 0 9.76/0.05/0.66, card 1 7.39/2.73/0.35, card 2 7.50/2.33/0.63; six rows @16 28.08/0.12/0.92, 23.20/5.36/0.57, 23.26/4.76/1.10; one row @1200 11.73/0.03/0.75, 8.77/3.50/0.24, 8.74/3.16/0.61; six rows @1200 32.55/0.11/1.11, 25.77/7.24/0.75, 26.34/6.05/1.39. Moving work from card 0 to cards 1 and 2 is worth more than any kernel under 1 ms (DERIVED, not priced).

'''
g=g[:a]+new+g[b:]
open('GOAL.md','w').write(g)
d=open('DIAGNOSIS.md').read()
row=lambda n,v:'| '+n+' | '+' | '.join(map(str,v))+' |'
v={'dense projections (Q5_K, Q8_0, shared expert)':(4392,9873,4126,9793),'routed experts gate/up':(1206,5634,1194,5825),'routed experts Down':(1285,5846,1306,6027),'state: post_y, hc_mix, prepare':(464,1768,618,2372),'overlapping launches (not assigned)':(71,801,113,3659),'host':(643,834,913,1136),'router and bf16':(434,690,727,1181),'copies and publishing':(773,2041,763,1916),'sparse attention, index, union':(455,482,1991,1248),'engram, head, rest':(91,101,76,111),'waiting for another card':(653,1054,687,497),'**sum of the parts**':(10468,29121,12513,33765),'**step with tracing**':(10468,29121,12513,33765)}
for n,x in v.items():
    d,c=re.subn(r'^\| '+re.escape(n)+r' \|.*$',lambda m:row(n,x),d,count=1,flags=re.M); assert c==1,n
i=d.index('\n| Block on'); d=d[:i]+'\n**Table renewed 12-25 02:55 by clmega: mega6 f174b892, trace clmega/work/traces/mega6-trace, only steps within 2 % of the untraced medians. The text below the table is from 22:23 and older.**\n'+d[i:]
open('DIAGNOSIS.md','w').write(d)
