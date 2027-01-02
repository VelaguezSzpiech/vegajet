# make_proof.py : writes clctx/src/proofs/long-all/{p,proof}.json and PROOF.md. Three rows at 1,048,000 (typical draft pass). Every part has its own one-card measurement (probe) of the same kernels;
# the claim per layer is cut to what the whole model gave for the part (forecast.py), where that is less.
import json,subprocess,sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import forecast as f
P='/srv/dev/projects/ds41-iq1m/'; d=P+'clctx/src/proofs/long-all'; os.makedirs(d,exist_ok=True)
off,cen,low,parts=f.forecast(f.BIG); o2,c2,l2,p2=f.forecast(f.MID); p8,cs,ix=(1000*x for x in parts[3])
r=lambda x:round(x,2)
q=[12.93,7.18,5.91]; s8=min(1,p8/(40*sum(q))); a1=f.probe('idx1e.log','s,3,174592')[0]; a2=f.probe('idx1e.log','l,3,174592')[0]; c3=f.probe('idx1d.log','3,523928,2,0')[0]
out=[dict(op='dense_q5k_'+n+'_p8',block='dense_q5k_m6',layers=40,delta_us=r(x*s8),mechanism='share_read',now_us=w,probe=dict(log='clprefill/work/cards/dqlines1.log',delta_us=x)) for n,x,w in zip(('q_b','o_a','o_b'),q,(39.13,32.9,39.31))]
import re
CS=[float(x) for x in sys.argv[1:2]] or [None]
out.append(dict(op='attention_core_rows',block=['csa_m6_t3'],layers=38,delta_us=r(min(CS[0],cs/38)),mechanism='less_work',now_us=63.92,probe=dict(log='clctx/work/cards/rows1b.log',delta_us=CS[0])))
# idx1e showed all its values but ended with rc=75 (junction 82 C at its end): no probe for the gate. Its times stay as now_us; the credit comes from the simulated kernels, 21 % off the new ones as measured.
def simu(n,old,new):
    log=f'clctx/work/idx/sum_{n}.json'; k=json.load(open(P+log))['kernels']; g=lambda c:{next(x for x in k if x.split('@')[0]=='vj_ds41_iq1m_'+a):b for a,b in c.items()}
    a,b=g(old),g(new); return dict(base=dict(log=log,kernels=a),new=dict(log=log,kernels=b)),sum(k[x]['us']*v for x,v in b.items())
s1,n1=simu('s_3_174592',{'wave_score_mx4_m6':1},{'idx_scan_pack':1,'idx_scan':1}); s2,n2=simu('l_3_174592',{'gather':3,'wave_score':3},{'idx_scan_pack':1,'idx_scan_list':1})
out+=[dict(op='index_scan',block=['wave_score'],layers=3,delta_us=r(min(a1,286.33-1.21*n1)),mechanism='less_work',now_us=286.33,simulated=s1),
 dict(op='index_scan',block=['wave_score','gather'],layers=4,delta_us=r(min(a2,3*41.3-1.21*n2)),mechanism='less_work',now_us=123.9,simulated=s2), # 3 x (9.0 + 32.3) us, trace comb2, without the selection
 dict(op='index_radix',block=['hist','digit','count','emit'],layers=3,delta_us=r(c3/3),mechanism='less_work',now_us=r(661.5/3),probe=dict(log='clctx/work/cards/idx1d.log',delta_us=r(c3/3)))]
tot=sum(x['layers']*x['delta_us'] for x in out); base=800.
ref='any logit bit differs for 1 to 6 rows at 1,200, 262,064 or 1,047,856; the draft mix saves less than the low end (%.2f ms at 262,064, %.2f ms at 1,047,856) or three rows less than 70 %% of theirs; a row count gets slower by more than 0.3 ms; a switch does not run. Program: clctx/work/all/read.py'%(f.mix(l2),f.mix(low))
json.dump(dict(id='long-all',before=dict(rows=3,layer_overhead_us=base),after=dict(rows=3,layer_overhead_us=round(base-tot/40,3)),evidence=dict(rows=dict(label='DERIVED',source='median of the draft passes'),layer_overhead_us=dict(label='DERIVED',source='one-card times of the parts, cut to the whole-model gain, spread over 40 layers')),refuted_if=ref),open(d+'/p.json','w'),indent=1)
pr=json.loads(subprocess.run([P+'gate/math_engine/iron-rule','ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json'],cwd=d,capture_output=True,text=True).stdout); assert pr['ok'],pr
V=lambda x:[r(x[m]) for m in f.M]
json.dump(dict(claim='Merged version iq1m/clctx-all, no new kernel: attention csarows, q_b / output_a / output_b as p8 and idxscan with idxcut together against all of them off. The three were measured one by one; new is only that they run together. Judged: three rows at 1,048,000, %.2f ms per step from the one-card times (index scan from the simulated kernels, 21 %% slower), cut to the whole-model gain where that was less. DERIVED for the draft mix: %.2f ms at 1,047,856 (low %.2f) and %.2f ms at 262,064 (low %.2f).'%(tot/1000,f.mix(cen),f.mix(low),f.mix(c2),f.mix(l2)),
 baseline_us=pr['baseline_us'],forecast_us=pr['forecast_us'],inputs=[
  dict(name='whole model, everything off, 1 to 6 rows, ms, at 1,047,856 and 262,064',label='MEASURED',value=[V(off),V(o2)],source='mean of rows3b, dmodel1, dmodel2; of rows3c, dmodel256'),
  dict(name='saved by p8, csarows, idxscan at 1,047,856, 1 to 6 rows, ms',label='MEASURED',value=[[r(x) for x in parts[m]] for m in f.M],source='dmodel1/2, hill2/3 and rows3b, idx1b'),
  dict(name='saved at 262,064, 1 to 6 rows, ms; idxscan there is DERIVED from one-card times',label='DERIVED',value=[[r(x) for x in p2[m]] for m in f.M],source='dmodel256, rows3c, idx1e, idx1d; clctx/work/all/forecast.py')],
 iron_rule=[['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']],impact=dict(rows=3,position=1048000,parts=out,step_us_saved=round(tot,1)),
 cpu_check=dict(log='clctx/work/all/cpu.log'),same_values='clprefill/work/dq/cpu2.log',active='IDXSCAN active rows=3',
 screen=dict(none='Unchanged kernels, each already measured on one card and in the whole model; new is only that all of them run in one step across three cards.'),refuted_if=ref,
 build=dict(new='clprefill/work/dq/build_new2.txt',old='cldense/work/p8_old.txt')),open(d+'/proof.json','w'),indent=1)
open(d+'/PROOF.md','w').write('# long-all\n\nThe merged version, everything on against everything off, at 262,064 and 1,047,856. Numbers: proof.json, written by clctx/work/all/make_proof.py. Reading rules: clctx/work/all/read.py.\n')
print('step_us_saved',round(tot,1),'whole-model parts',round(p8),round(cs),round(ix))
