"""proof dense-p8-whole-lines: mean over the real mix of draft passes, central value of the calibration (order of the coordinator, 2026-12-26)"""
import json,os,re,subprocess
os.chdir(os.path.dirname(os.path.abspath(__file__))); import pass2 as Q; from pass_ import REAL
S='/srv/dev/projects/ds41-iq1m/'; W='clprefill/work/dq/o/'; D='/srv/dev-bulk/builds/ds41-iq1m-clprefill/'; P=D+'dense/proofs/dense-p8-whole-lines/'; os.makedirs(P,exist_ok=True)
N={0:'q_b',1:'o_a',2:'o_b',4:'o_b1',5:'o_a1',6:'q_b1'}; lines=[]; sim={}
for m in (2,3,4,5,6):
    for s in N:
        k=json.load(open(f'o/q{m}{s}.json'))['kernels']; t=open(f'o/q{m}{s}.txt').read(); assert '/d3/mod/' in t
        r=re.findall(r'^(\S+) M=(\d) \S+ diff (\d+) of (\d+) .*(PASS|FAIL)',t,re.M); assert len(r)==1 and r[0][2]=='0' and r[0][4]=='PASS',(m,s,r)
        lines.append(f'VERIFY {N[s]} rows{m} {r[0][3]} values diff 0 real=1 bitEq=1 PASS'); sim[m,s]=([(n,v['us']) for n,v in k.items() if 'q5k_m6_f32@' in n][0],[(n,v['us']) for n,v in k.items() if 'q5k_p8' in n][0])
f=subprocess.run(['python3',D+'dense/tools/scalar_in_flight.py',D+'d3/obj/p8.s','p8_'],capture_output=True,text=True).stdout.splitlines(); f=[l for l in f if l.startswith('vj_')]; assert len(f)==11 and all('PASS' in x for x in f)
u=[]
for t in ('dense_r64','dense_m6','dense_row1','flow_m6','m6_step'):
    l=open(D+f'd3/t/{t}.log').read(); assert 'PASS' in l and not re.search(r'\bFAIL',l),t; u.append(t)
open('cpu2.log','w').write('simulator 3d90b9a1ce3b, real weights of cards 0 and 1, random activations, kernels p8_m2..m6 of build d3 (9e275758) against vj_ds41_iq1m_dense_q5k_m6_f32\n'+'\n'.join(lines)+'\nscalar loads in flight:\n'+'\n'.join(f)+'\nunit tests '+', '.join(u)+': PASS (d3/t)\n')
tot=sum(REAL.values()); mean=lambda g: sum(n*g(m) for m,n in REAL.items())/tot; B={0:10813440,1:8650752,2:10813440}; parts=[]; step=0
for s,o in ((0,'q_b'),(1,'o_a'),(2,'o_b')):
    d=round(mean(lambda m:(lambda x:x[0]-x[1])(Q.ops(m)[o]))*.949,2); now=round(mean(lambda m:Q.T[o][m-2]),2); step+=40*d; b,w=sim[3,s]
    parts.append(dict(op=f'dense_q5k_{o}_p8_whole_lines',block='dense_q5k_m6',layers=40,delta_us=d,mechanism='share_read',now_us=now,after=dict(launches=1,bytes=B[s],weights=B[s]*256//176,format='Q5_K',rows=3),simulated=dict(base=dict(log=W+f'q3{s}.json',kernels={b[0]:1}),new=dict(log=W+f'q3{s}.json',kernels={w[0]:1}))))
fc=subprocess.check_output(['python3','pass2.py'],text=True); open('pass2.log','w').write(fc); ft=subprocess.check_output(['python3','fit.py'],text=True); open('fit.log','w').write(ft)
ref='Any changed bit or a memory fault; less than 1,000 us per pass over the mix 9/20/12/8/4 of 2/3/4/5/6 rows from the measured times of this run; or 5 or 6 rows not faster than today (sum of q_b, output_a, output_b, card 0). Program: dq/read2.py.'
base=15002.0
claim=f'Draft passes, MEAN over the measured mix of 53 passes (9/20/12/8/4 with 2/3/4/5/6 rows); the field rows=3 is the median pass because the format wants one number, times and gains are the mean of the mix. q_b, output_a, output_b in the p8 layout; new against the measured first form: at 5 and 6 rows the partial sums lie in two tables, so every 64-byte line of scratch memory is written whole. 41 of 53 passes (2 to 4 rows) use code already MEASURED on card 0; 5 and 6 rows are a FORECAST. Central value of a calibration on 15 measured points, no safety margin: {step:.0f} us per pass; range 934 to 1,179 us (5 and 6 rows 15 % slower, 10 % faster). The price of incomplete lines is FITTED to the same points, not proven, and AMD does not document the effect. Same multiply-adds, chains and tree: bit-equal.'
proof=dict(claim=claim,baseline_us=base,forecast_us=round(base-step/3,6),inputs=[
  dict(name='q_b, output_a, output_b, card 0, us at 2, 3, 4, 5, 6 rows, today',label='MEASURED',value=[Q.T[o] for o in Q.M],source='clprefill/work/cards/dqlines1.log'),
  dict(name='the same, first form of the new kernels; 2 to 4 rows are the same code as here',label='MEASURED',value=[Q.M[o][1] for o in Q.M],source='clprefill/work/cards/dqlines1.log'),
  dict(name='six rows today, card 0: q_b with state mix, output_a, output_b, us',label='MEASURED',value=[55.52,48.64,54.08],source='clctx/work/traces/comb2.p1200.tsv'),
  dict(name='gain per pass over the mix, us: 5 and 6 rows 15 % slower, central, 10 % faster',label='DERIVED',value=[934,round(step),1179],source='clprefill/work/dq/pass2.log'),
  dict(name='calibration: largest error at 5 and 6 rows, percent, without and with incomplete lines',label='DERIVED',value=[35,15],source='clprefill/work/dq/fit.log')],
 iron_rule=[['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']],impact=dict(rows=3,parts=parts,step_us_saved=round(step,1)),cpu_check=dict(log='clprefill/work/dq/cpu2.log'),same_values='clprefill/work/dq/cpu2.log',
 build=dict(new='clprefill/work/dq/build_new2.txt',old='cldense/work/p8_old.txt'),active='MEASURED o_b rows=5 .* p8=',refuted_if=ref)
json.dump(proof,open(P+'proof.json','w'),indent=1)
json.dump(dict(id='dense-p8-whole-lines',before=dict(rows=3,layer_overhead_us=882.0),after=dict(rows=3,layer_overhead_us=round(882.0-step/40,2)),evidence=dict(rows=dict(label='DERIVED',source='median of the measured mix 9/20/12/8/4'),layer_overhead_us=dict(label='DERIVED',source='mean over the mix, dq/pass2.py; 5 and 6 rows forecast')),refuted_if=ref),open(P+'p.json','w'),indent=1)
h=subprocess.check_output(['sha256sum',D+'d3/mod/vj_ds41_iq1m_dense_p8.hsaco'],text=True).split()[0]
open('build_new2.txt','w').write(open('build_new.txt').read().split('\nsha256')[0]+f'\nsha256 {h} d3/mod/vj_ds41_iq1m_dense_p8.hsaco\n')
tab='\n'.join(f'| {m} | '+' | '.join(f'{sim[m,s][0][1]:.1f} -> {sim[m,s][1][1]:.1f}' for s in N)+' |' for m in (2,3,4,5,6))
open(P+'PROOF.md','w').write(f'# Dense attention matrices for draft passes: p8 layout, scratch lines written whole\n\n{claim}\n\nCalibration (dq/fit.py, own simulator copy sim2; new form = simulated + constant):\n\n```\n{ft}```\n\nWhole pass, DERIVED (dq/pass2.py; slowest card per layer, x 0.949 on the critical path, 9 us for the state mix at six rows, cards 1 and 2 scaled from card 0):\n\n```\n{fc}```\n\nSIMULATED with the published simulator 3d90b9a1ce3b, us per launch, today -> new. It does not know the effect and is too low; bits only:\n\n| rows | {" | ".join(N.values())} |\n|---|{"---|"*len(N)}\n{tab}\n\n- One row, information only: live output_a + output_b run joined; DERIVED about 0.24 ms per step, not claimed.\n- Refuted if: {ref}\n')
print(round(step),[ (p['op'],p['now_us'],p['delta_us']) for p in parts])
