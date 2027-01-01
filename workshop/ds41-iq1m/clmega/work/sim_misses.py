#!/usr/bin/env python3
"""sim_misses.py > sim-misses.tsv: one-row launches where the simulator is off by about 10 % or more. Card = medians of the whole-step trace."""
import collections,statistics as s
W='/srv/dev/projects/ds41-iq1m/clmega/work'; T=W+'/traces/mega12-trace-p1200.tsv'
M='/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf'
I='/srv/dev/projects/ds41-iq1m/clkern/work/pair/in.bin'; R='/srv/dev/projects/ds41-iq1m/iq1s/work/splitS/test-prose/trace'
P=collections.defaultdict(list); row={}
for l in open(T):
    t=l.rstrip('\n').split('\t')
    if t[0]=='M': cur=t[2]
    elif t[0]=='P' and cur=='1' and int(t[10]): k=t[4].split('@')[0]; P[k,t[2]].append((int(t[11])-int(t[10]))*.04); row.setdefault(k,t)
e=lambda l:f'{W}/e1/probe {M} {I} {R} {W}/mod/m10 {l} 100'; x=f'{W}/mix/real --gpu {I} {W}/mod/m10'
y=f'{W}/rgu/probe {M} {I} {W}/mod/m10 {W}/rgu/rgu.hsaco 7'
L=[('vj_ds41_iq1m_gu_row1_m6_f32_q1_0',17.227,'120 x 1024',e(4),'after routed task copy; 39 rows per group'),
   ('vj_ds41_iq1m_gu_row1_m6_f32_iq1s',35.715,'180 x 320',e(7),'card 2 is 3 us faster than cards 0 and 1, not explained; 26 rows per group'),
   ('vj_ds41_iq1m_mixpair_qa',16.197,'180 x 320',x,'always directly after post_y_m6'),
   ('vj_ds41_iq1m_mixpair_gu',14.314,'180 x 320',x,'always directly after post_y_m6'),
   ('vj_ds41_iq1m_bf16_row1_pub_m1',7.956,'120 x 320',y,'writes logits and flag to host memory, which the simulator does not have'),
   ('vj_ds41_iq1m_dense_q5k_gu_row1_f32',12.469,'120 x 320',y,'card 1 after the router, card 2 after the wait launch: same time, so no launch-after-writer penalty (after_writer.py)'),
   ('vj_ds41_iq1m_down_m6_f32_iq2xs',35.595,'640 x 256',e(39),'borderline'),
   ('vj_ds41_iq1m_gu_m6_f32_iq2xs',58.712,'576 x 256',e(39),'below 10 %, for comparison')]
print('kernel','groups x block (simulated)','card','launches','card median us','simulator us','simulator minus card %','simulator command (forecast PROGRAM ARGS, model cacb64f1549c, no parameters)','note',sep='\t')
for k,us,g,c,n in L:
    hit=[(r,v) for (q,r),v in sorted(P.items()) if q==k]
    if not hit: print(k,'NOT IN TRACE',sep='\t')
    for r,v in hit: m=s.median(v); print(k,g,r,len(v),f'{m:.2f}',f'{us:.2f}',f'{100*(us/m-1):+.1f}',c,n,sep='\t')
print('# card times:',T,'(rows with M = one row, 1,200 tokens). Launch arguments of every card launch are in column 18 there (hex), grid and block in 6 to 15; one tick is 40 ns.')
