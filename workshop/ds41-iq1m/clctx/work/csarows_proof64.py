# writes proofs/csarows/{p,proof}.json: every number from the logs csa64/sum_*.json, csa64/rows_cpu.log and the traces comb2.*
import json, subprocess, statistics as st, re, collections, sys
W='/srv/dev/projects/ds41-iq1m/clctx/work/'; IR='/srv/dev/projects/ds41-iq1m/gate/math_engine/iron-rule'; T3='vj_ds41_iq1m_csa_m6_f32_t3'; ERR=float(re.search(r'SIM_ERROR *= *([\d.]+)',open('/srv/dev/projects/ds41-iq1m/gate/math_engine/engine/lessons.py').read())[1])
def sim(n):
    d=json.load(open(W+f'csa64/sum_{n}.json')); assert d['rc']==0 and not d['failed'],n
    return {k:v['us'] for k,v in d['kernels'].items() if 'csa' in k}
def pair(n):
    k=sim(n); o=next(x for x in k if '_rows_' not in x); w=next(x for x in k if '_rows_' in x); return o,k[o],w,k[w]
def now(f,card):   # mean us per launch over the 38 layers with picks, both arms
    out=[]
    for l in subprocess.run([sys.executable,'-I',W+'csa_rows.py',W+'traces/'+f],capture_output=True,text=True).stdout.splitlines():
        if f"'{card}', 'csa_m6_f32_t3" in l: v=[float(x) for x in l.split('sum ')[1].split()[1:]]; assert len(v)==40; out+=v[2:]
    return st.mean(out)
n1,n2=now('comb2.p1200.tsv',0),now('comb2.p1047920.tsv',0); o1,a1,w1,b1=pair('1200'); o2,a2,w2,b2=pair('1m'); _,a3,_,b3=pair('3r1200'); _,a4,_,b4=pair('3r1m')
d1=n1*(1-b1/a1); d2=n2*(1-b2/a2-ERR); d2c=round(d2,1); base=json.load(open(W+'tidy/proofs/idxsplit/proof.json'))
print(f'1,200: now {n1:.1f} sim {a1:.1f}->{b1:.1f} saves {d1:.1f} us x38 = {d1*.038:.2f} ms | 1M: now {n2:.1f} sim {a2:.1f}->{b2:.1f} saves {n2*(1-b2/a2):.1f}, less {ERR:.0%}: {d2:.1f} x38 = {d2*.038:.2f} ms | 3 rows {a3:.1f}->{b3:.1f} x38 = {(a3-b3)*.038:.2f}, 1M {a4:.1f}->{b4:.1f} = {(a4-b4)*.038:.2f}')
M=lambda n,v,s:dict(name=n,label='MEASURED',value=v,source=s); D=lambda n,v,s:dict(name=n,label='DERIVED',value=v,source=s)
cpu=open(W+'csa64/rows_cpu.log').read(); c=re.search(r'cases (\d+) bit-equal (\d+)',cpu); assert c and c[1]==c[2] and 'FAIL' not in cpu; d='proofs/csarows'
before=json.load(open('proofs/idxsplit/p.json'))['after']['layer_overhead_us']
json.dump({'id':'csarows','before':{'rows':6,'layer_overhead_us':before},'after':{'rows':6,'layer_overhead_us':round(before-38*d2c/40,3)},'evidence':{'rows':{'label':'MEASURED','source':'comb2, six-row step'},'layer_overhead_us':{'label':'DERIVED','source':f'before: as after proof idxsplit; after: minus 38 x {d2c} us / 40 layers'}},'refuted_if':'any output bit differs, or less than 15 us per launch saved at 1,200 or 45 us at the 1M overlap on card 0; whole model (rowsmodel.sh, off and on in turn in one load): any logit bit differs for 1 to 6 rows, one row changes by more than 0.3 ms, or 3 or 6 rows save less than half of 38 x the launch saving measured in rows1a at the overlap of the picks measured in that run (at 1,200: 0.40 and 0.29 ms; at the picks of rows1a for 1M: 1.12 and 1.32 ms)'},open(d+'/p.json','w'),indent=1)
r=json.loads(subprocess.run([IR,'ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json'],cwd=d,capture_output=True,text=True).stdout); assert r['ok'],r
json.dump({'claim':f'Attention core for two to six rows. Judged at 1,048,000, six rows: {38*d2c/1000:.2f} ms per step; also at 1,200: about {38*d1/1000:.2f} ms (without the allowance for the simulator), three rows {38*(a3-b3)/1000:.2f} ms at 1,200 and {38*(a4-b4)/1000:.2f} ms at the 1M overlap. Today every wave reads every row that any of its three tokens sees and computes it for all three; at 1M the tokens share few picks, so up to two thirds of the arithmetic is thrown away. New: a wave reads only the rows its own token sees, scores first, then values; one decoded row serves four or five heads. Same bits. Switch csarows (bit 53). Known difference: a NaN code in a row makes NaN only in tokens that see the row, today also in tokens that do not.',
 'baseline_us':r['baseline_us'],'forecast_us':r['forecast_us'],
 'inputs':[M('attention core now, six rows, card 0, mean of the 38 layers with picks, us: at 1,200; at 1,047,920',[round(n1,1),round(n2,1)],'clctx/work/traces/comb2.p1200.tsv, comb2.p1047920.tsv, packet times'),
  D('same kernels in the simulator, us, today and new: six rows at 1,200 (union 608); six rows, picks not shared; three rows at 1,200; three rows, picks not shared',[[a1,b1],[a2,b2],[a3,b3],[a4,b4]],'clctx/work/csa64/sum_*.json; private copy of the simulator with bank_mask corrected (bit i = lanes 4i to 4i+3), same time model'),
  D('layers with picks',38,'layers 0 and 1 have none and keep the old kernel (one plane, 80 us)')],
 'iron_rule':[['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']],
 'impact':{'rows':6,'position':1048000,'parts':[{'op':'attention_core','block':['csa_m6_t3'],'layers':38,'delta_us':d2c,'mechanism':'less_work','now_us':round(n2,1),
   'simulated':{'base':{'log':'clctx/work/csa64/sum_1m.json','kernels':{o2:1}},'new':{'log':'clctx/work/csa64/sum_1m.json','kernels':{w2:1}}}}],'step_us_saved':round(38*d2c,1)},
 'cpu_check':{'log':'clctx/work/csa64/rows_cpu.log'},'active':'MEASURED us per launch M=6 heads=24 |CSAROWS active card=0',
 'refuted_if':'any output bit differs, or less than 15 us per launch saved at 1,200 or 45 us at the 1M overlap on card 0; whole model (rowsmodel.sh, off and on in turn in one load): any logit bit differs for 1 to 6 rows, one row changes by more than 0.3 ms, or 3 or 6 rows save less than half of 38 x the launch saving measured in rows1a at the overlap of the picks measured in that run (at 1,200: 0.40 and 0.29 ms; at the picks of rows1a for 1M: 1.12 and 1.32 ms)'},open(d+'/proof.json','w'),indent=1)
