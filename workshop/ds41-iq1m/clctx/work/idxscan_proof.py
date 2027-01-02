# writes proofs/idxscan/{p,proof}.json (run inside tidy): all numbers from idx/forecast.py, idx/sum_*.json, idx/cpu.log and trace comb2
import json, subprocess, sys, re, os, io, contextlib, runpy
W='/srv/dev/projects/ds41-iq1m/clctx/work/'; IR='/srv/dev/projects/ds41-iq1m/gate/math_engine/iron-rule'; d='proofs/idxscan'; os.makedirs(d,exist_ok=True)
b=io.StringIO()
with contextlib.redirect_stdout(b): g=runpy.run_path(W+'idx/forecast.py')
print(b.getvalue()); f,mix,sim=g['f'],g['mix'],g['sim']; F=1.21; s6,b6,l6=sim('s_6_174592'),sim('s_6_349184'),sim('l_6_174592'); r1=lambda x:round(x,1)
scan3=g['a6']-(s6['idx_scan']+s6['idx_scan_pack'])*F; scan1=g['b6']-(b6['idx_scan']+b6['idx_scan_pack'])*F; lst=6*(g['ga']+g['ws'])-(l6['idx_scan_list']+l6['idx_scan_pack'])*F; sel=g['s6']-l6['idx_select16k']*F
slow,lo,mixlo=g['slow'],g['lo'],g['mixlo']
cpu=open(W+'idx/cpu.log').read(); c=re.search(r'cases (\d+) bit-equal (\d+)',cpu); assert c and c[1]==c[2] and 'FAIL' not in cpu
before=json.load(open('proofs/csarows/p.json'))['after']['layer_overhead_us']; tot=3*r1(scan3)+r1(scan1)+4*r1(lst); assert abs(tot+4*sel-f[6])<3
ref='any score bit or pick differs; one card (idxscan_probe.sh): less than half of the forecast saved per launch group; whole model (idxmodel.sh, off and on in turn in one load, 1,047,856): any logit bit differs for 1 to 6 rows, one row saves less than %.2f ms, three rows less than %.2f ms or six rows less than %.2f ms (half of the forecast each)'%tuple(f[m]/2000 for m in (1,3,6))
json.dump({'id':'idxscan','before':{'rows':6,'layer_overhead_us':before},'after':{'rows':6,'layer_overhead_us':round(before-tot/40,3)},'evidence':{'rows':{'label':'MEASURED','source':'comb2, six-row step'},'layer_overhead_us':{'label':'DERIVED','source':f'before: as after proof csarows; after: minus {tot:.1f} us / 40 layers'}},'refuted_if':ref},open(d+'/p.json','w'),indent=1)
r=json.loads(subprocess.run([IR,'ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json'],cwd=d,capture_output=True,text=True).stdout); assert r['ok'],r
M=lambda n,v,s:dict(name=n,label='MEASURED',value=v,source=s); D=lambda n,v,s:dict(name=n,label='DERIVED',value=v,source=s); T='clctx/work/traces/comb2.p1047920.tsv, card 0, packet times'
part=lambda op,block,layers,delta,now,base,new:{'op':op,'block':block,'layers':layers,'delta_us':r1(delta),'mechanism':'less_work','now_us':r1(now),'simulated':{'base':base,'new':new}}
def kern(n,names):
    k=json.load(open(W+f'idx/sum_{n}.json'))['kernels']; return {'log':f'clctx/work/idx/sum_{n}.json','kernels':{x:v['runs'] for x,v in k.items() if x.split('@')[0].replace('vj_ds41_iq1m_','') in names}}
json.dump({'claim':f'Judged here: scans and late lists, six rows, {tot/1000:.2f} ms. The selection (4 x {sel:.0f} us more, all row counts) is left out of the judgement because the simulator has its old kernel wrong (109 us, measured 169); the one-card run measures it. Everything together at 1,048,000, saved per step: one row {f[1]/1000:.2f} ms, three rows {f[3]/1000:.2f} ms, six rows {f[6]/1000:.2f} ms, over the draft mix {mix/1000:.2f} ms; at least {lo[1]/1000:.2f} / {lo[3]/1000:.2f} / {lo[6]/1000:.2f} and {mixlo/1000:.2f} ms if every late head needs the old order of the sum (new kernels taken 21 % slower than simulated, as csarows ran). One key per lane with the queries in scalar registers; late layers score all rows from the key plane without a copy; the last 512 of 16,384 are chosen by a search over the score value with counts instead of a radix pass. Same scores and picks, ties included. Switch idxscan (bit 54).',
 'baseline_us':r['baseline_us'],'forecast_us':r['forecast_us'],
 'inputs':[M('now at 1,047,920, us per launch: scan of 174,592 and 349,184 keys for one row and for six; gather; score of 16,384; selection for one and for six rows',[r1(g[k]) for k in ('a1','b1','a6','b6','ga','ws','s1','s6')],T),
  D('saved per step by row count, us (2, 4 and 5 rows on straight lines)',{m:round(f[m]) for m in sorted(f)},'clctx/work/idx/forecast.py from idx/sum_*.json'),
  M('new long kernels against the simulator',1.21,'csarows, rows1a on card 0: 17 to 21 % slower'),
  D('late scores for 1, 3 and 6 rows if the scales of a query spread so far that the old order of the sum is needed, us simulated; not faster than today at three rows',slow,'clctx/work/idx/r_l,*,174592_9.log'),
  D('unsure: the old selection ran 1.55 times as long as simulated; if the new one does too, 4 x 9 us less are saved',36,'comb2 against idx/sum_l_6_174592.json')],
 'iron_rule':[['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']],
 'impact':{'rows':6,'position':1048000,'parts':[
   part('index_scan',['wave_score'],3,scan3,g['a6'],kern('s_6_174592',['wave_score_mx4_m6']),kern('s_6_174592',['idx_scan','idx_scan_pack'])),
   part('index_scan',['wave_score'],1,scan1,g['b6'],kern('s_6_349184',['wave_score_mx4_m6']),kern('s_6_349184',['idx_scan','idx_scan_pack'])),
   part('index_scan',['wave_score','gather'],4,lst,6*(g['ga']+g['ws']),kern('l_6_174592',['wave_score','gather']),kern('l_6_174592',['idx_scan_list','idx_scan_pack']))],'step_us_saved':round(tot,1)},
 'cpu_check':{'log':'clctx/work/idx/cpu.log'},'active':'MEASURED us per pass |IDXSCAN active','refuted_if':ref},open(d+'/proof.json','w'),indent=1)
