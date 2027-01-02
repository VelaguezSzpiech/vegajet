import json,subprocess
IR='/srv/dev/projects/ds41-iq1m/gate/math_engine/iron-rule'; d='/srv/dev/projects/ds41-iq1m/clctx/src/proofs/longchain'
import os; os.makedirs(d,exist_ok=True)
def run(o,save):
    ref="one row wrong or not bit-equal to the unchained path (logits, picks) at 262,128 or 1,047,920, a host stop word set, or less than 1 ms saved per one-row step at 262,128."
    p=dict(id='longchain',before=dict(rows=1,layer_overhead_us=o),after=dict(rows=1,layer_overhead_us=round(o-1680/40,3)),
      evidence=dict(rows=dict(label='MEASURED',source='union1.log, one-row walk'),layer_overhead_us=dict(label='DERIVED',source='before: fitted so that the step is the measured 15.29 ms at 262,064; after: minus 1,680 us / 40 layers')),refuted_if=ref)
    json.dump(p,open(d+'/p.json','w'),indent=1)
    return json.loads(subprocess.run([IR,'ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json'],cwd=d,capture_output=True,text=True).stdout),ref
r,_=run(300.0,0); o=round(300+(15292-r['before']['step_us'])/40,3); r,ref=run(o,1); print(o,r['before']['step_us'],r['ok'],r.get('reasons'))
S='clctx/work/longchain_idle.log'
M=lambda n,v,s=S:dict(name=n,label='MEASURED',value=v,source=s); D=lambda n,v,s=S:dict(name=n,label='DERIVED',value=v,source=s)
q=dict(claim='LONG CONTEXT ONLY, judged at position 262,144, one row: from 32,768 index rows on the selection of layers 2, 8, 14, 20, 24, 28, 32 and 36 is queued inside the layer chain, as it already is below that. Today the host waits three times per such layer (end of the layer before, query and new key, selection) while no card works. The computing launches are the same as outside the chain (tests/same_math.py on the launch lists, one and six rows, 262,128 and 1,047,920); added are flags, copies and one small launch that turns block-local ids into row ids for layers 24 to 36. The first build (long5) took the router, HC mix and Engram kernels of the other layers here and was refuted as not bit-equal (long5a-256k: 0/5); that variant is now the separate switch longsum. Switch longchain, off by default.',
 baseline_us=r['baseline_us'],forecast_us=r['forecast_us'],inputs=[
 M('no card works, one row, us per step at 15,984 (chained) / 262,064 / 1,047,920 (not chained)',[127,2216,3028]),
 M('the same, six rows',[355,4265,3756]),
 M('one row at 262,064, idle before and after the selection, us: three layers 2/8/14; layer 20; four layers 24 to 36',[755,311,807]),
 M('six rows at 262,064, the same',[1377,449,1195]),
 M('one row at 1,047,920, the same; six rows; without the 303 us inside the selection of layer 20, which belong to idxsplit20',[665,340,786,1265,375,1047]),
 M('idle around these layers where they are chained today (15,984), one row and six rows: what stays',[35,22]),
 dict(name='new launches: selection flag, id remap, their packets, us per step, taken off',label='ESTIMATE',value=160,source='eight flags of about 13 us in union1, long_sel 3.8 us each (eight launches, 30 us, simulator, long_tight.log), rest packets; 25 launches more per step in the recorded list (2,240 to 2,265)'),
 dict(name='what differs from the precedent, which had four source layers (2, 8, 14, 20) at position 16 on a short text: here (1) eight layers, 24 to 36 with the block list of layer 20 and ids mapped back on card 0 by a new kernel; (2) a long scan, so the host reaches the wait early and the cards run dry for the whole hand-over; (3) one flag more, from the scan to cards 1 and 2, and with idxsplit three cards for layer 20 (at 1M one row, at 256K only six rows); (4) the host waits at the router with a limit and reads a stop word. So 160 us per layer are carried over, not the 210 claimed; the 50 on top rest on the idle times of this position',label='DERIVED',value=[4,8],source='clctx/work/longchain_idle.log, core/ds41_iq1m_long_chain.hpp'),
 dict(name='the one measurement that refutes it: paired step, one row, 262,128, same load, all switches equal except longchain (bit 58): less than 1,000 us saved, or the trace still shows idle cards before and after the selections (873 of the 1,873 us or more left)',label='DERIVED',value=1000,source='clctx/work/long5.sh'),
 dict(name='correction from cycle 3 (idxsplit measured 3,455 against 2,100): that forecast was a sum of packet times and left out 62 us host gap per layer. This one is made of idle times, gaps included, so nothing is added',label='MEASURED',value=62,source='clctx loop LEARN, cycle 3'),
 D('saving per step, us: one row 256K, six rows 256K, one row 1M, six rows 1M',[1680,2840,1600,2500]),
 M('precedent, paired run of flow-chain-all40 at position 16, one row: ms per step with four index source layers outside and inside the chain; another change of the same commit was in the candidate (forecast 160 us), so (800-160)/4 = 160 us per layer are counted as measured',[15.68,14.88],'flow/work/cards/all40_p16_ab2.log'),
 D('stays: the host wait for the expert choice in all 40 layers. Host reads the router result while the cards run the shared expert, sends experts from RAM, then queues the routed work; the next layer is queued behind it. The cards run dry only if the host is late; at 15,984 all idle time together is the 127 us above. Idle time elsewhere at 262,064 (343 us, six rows 1,202) is not explained and not claimed',127),
 D('time limits, seconds: host 2 (a layer takes under 0.05), then a message with layer and card, every later step is refused, no launch follows; cards 20 (500,000,000 ticks of 25 MHz; the comments in the kernels say 5), the drain after a stop waits 25. Invalid or missing picks: ids 0 to 511 and a stop word',[2,20,25],'tests/test_iq_long_chain.cpp stop, core/ds41_iq1m_long_chain.hpp'),
 D('queries for cards 1 and 2 must move in host memory from 639,232 to 909,312: chained, the windows of the layer before (622,592 to 750,592) are still unread there. Block lists stay on card 0. No new memory, plan and experts unchanged',[639232,909312],'core/ds41_iq1m_prefill_m6.hpp kFlowNewWinD2hOff')],
 iron_rule=[['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']],
 impact=dict(rows=1,position=262144,parts=[dict(op='host_wait',block=['host','untraced'],layers=8,delta_us=210.0,mechanism='overlap',probe=dict(log='flow/work/cards/all40_p16_ab2.log',delta_us=160.0))],step_us_saved=1680.0),
 cpu_check=dict(log='clctx/work/longchain_cpu.log'),
 screen=dict(none='The waits lie between three cards and the host in the whole layer chain; one card alone has neither the peers nor the host work.'),
 active='LONG_CHAIN ran layers=8 rows=1 ',refuted_if=ref)
json.dump(q,open(d+'/proof.json','w'),indent=1)
