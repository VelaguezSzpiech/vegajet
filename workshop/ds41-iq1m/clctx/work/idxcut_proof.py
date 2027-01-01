# writes proofs/idxcut/{p,proof}.json (run inside tidy): numbers from idx/forecast2.py, idx/cut_*.json, idx/cutcpu.log and trace comb2. Judged: the radix chain of layers 2, 8, 14; pack and merges are only told.
import json, subprocess, re, os, io, contextlib, runpy
W='/srv/dev/projects/ds41-iq1m/clctx/work/'; IR='/srv/dev/projects/ds41-iq1m/gate/math_engine/iron-rule'; d='proofs/idxcut'; os.makedirs(d,exist_ok=True)
b=io.StringIO()
with contextlib.redirect_stdout(b): g=runpy.run_path(W+'idx/forecast2.py')
print(b.getvalue()); r1=lambda x:round(x,1); F,s,sim,t=g['F'],g['s'],g['sim'],g['t']; a=sim(6,2)
old=sum(t(n,256 if 'digit' in n else g['G'],6)*k for n,k in g['CH']); osim=sum(s(a,n)*k for n,k in g['CH']); new=F*g['new'][6][0]; dl=r1(old-new); tot=3*dl
cpu=open(W+'idx/cutcpu.log').read(); c=re.search(r'cases (\d+) bit-equal (\d+)',cpu); assert c and c[1]==c[2] and 'FAIL' not in cpu
f,lo=g['f'],g['lo']; before=json.load(open('proofs/idxscan/p.json'))['after']['layer_overhead_us']
ref='any pick, block list or handed-over key differs; one card (idxcut_probe.sh): the three cuts with their merge save less than 50 % of the forecast; whole model (idxmodel.sh together with idxscan): rules of idxmodel_read.py'
json.dump({'id':'idxcut','before':{'rows':6,'layer_overhead_us':before},'after':{'rows':6,'layer_overhead_us':round(before-tot/40,3)},'evidence':{'rows':{'label':'MEASURED','source':'comb2, six-row step'},'layer_overhead_us':{'label':'DERIVED','source':f'before: as after proof idxscan; after: minus {tot:.1f} us / 40 layers'}},'refuted_if':ref},open(d+'/p.json','w'),indent=1)
r=json.loads(subprocess.run([IR,'ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json'],cwd=d,capture_output=True,text=True).stdout); assert r['ok'],r
k=json.load(open(W+'idx/cut_6_2.json'))['kernels']; name=lambda n:next(x for x in k if x.split('@')[0]=='vj_ds41_iq1m_'+n)
json.dump({'claim':f'Selection of a cut of the index (layers 2, 8, 14) in two launches instead of eleven, and the merge of the cuts by counting. Judged: the radix chain at six rows, {tot/1000:.2f} ms. With the shorter merges, saved per step at 1,048,000: one row {g["cut"][1]/1000:.2f}, three {g["cut"][3]/1000:.2f}, six {g["cut"][6]/1000:.2f} ms; together with idxscan one row {f[1]/1000:.2f} ms (at least {lo[1]/1000:.2f}), three {f[3]/1000:.2f}, six {f[6]/1000:.2f}, draft mix {g["mix"]/1000:.2f} ms (new kernels taken 21 % slower than simulated). Same picks, ties included. Same switch, idxscan (bit 54).',
 'baseline_us':r['baseline_us'],'forecast_us':r['forecast_us'],
 'inputs':[dict(name='radix chain of one cut now, card 0, one and six rows, with cut_pack, us',label='MEASURED',value=[r1(g['now'][1]),r1(g['now'][6])],source='clctx/work/traces/comb2.p1047920.tsv, packet times'),
  dict(name='merge now, one plane and two planes (layer 20), one and six rows, us',label='MEASURED',value=[[r1(x) for x in g['mg'][m]] for m in (1,6)],source='same trace'),
  dict(name='new launches x 1.21, us: keep + pack, merge, merge of layer 20, for 1, 3 and 6 rows',label='DERIVED',value={m:[r1(F*x) for x in g['new'][m]] for m in (1,3,6)},source='clctx/work/idx/cut_*.json')],
 'iron_rule':[['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']],
 'impact':{'rows':6,'position':1048000,'parts':[{'op':'index_radix','block':['hist','digit','count','emit'],'layers':3,'delta_us':dl,'mechanism':'less_work','now_us':r1(old),
   'simulated':{'base':{'log':'clctx/work/idx/cut_6_2.json','kernels':{name(n):q for n,q in g['CH']}},'new':{'log':'clctx/work/idx/cut_6_2.json','kernels':{name('idx_cut_keep'):1,name('idx_cut_pack'):1}}}}],'step_us_saved':r1(tot)},
 'cpu_check':{'log':'clctx/work/idx/cutcpu.log'},'active':'MEASURED us per pass |IDXSCAN active','refuted_if':ref},open(d+'/proof.json','w'),indent=1); print('sim old',osim,'measured',old)
