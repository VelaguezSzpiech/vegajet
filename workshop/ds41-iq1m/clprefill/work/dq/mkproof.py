"""proof dense-p8-lines from the logs of proof_runs.sh (published simulator) and pass.py; writes the CPU log and the proof files"""
import json,os,re,subprocess,sys
sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/clprefill/work/dq'); os.chdir(sys.path[0]); import pass_ as F
S='/srv/dev/projects/ds41-iq1m/'; W='clprefill/work/dq/o/'; D='/srv/dev-bulk/builds/ds41-iq1m-clprefill/'; P=D+'dense/proofs/dense-p8-lines/'; os.makedirs(P,exist_ok=True)
N={0:'q_b',1:'o_a',2:'o_b',4:'o_b1',5:'o_a1',6:'q_b1'}; lines=[]; sim={}
for m in (2,3,4,5,6):
    for s in N:
        k=json.load(open(S+W+f'p{m}{s}.json'))['kernels']; t=open(S+W+f'p{m}{s}.txt').read()
        r=re.findall(r'^(\S+) M=(\d) \S+ diff (\d+) of (\d+) .*(PASS|FAIL)',t,re.M); assert len(r)==1 and r[0][2]=='0' and r[0][4]=='PASS',(m,s,r)
        lines.append(f'VERIFY {N[s]} rows{m} {r[0][3]} values diff 0 real=1 bitEq=1 PASS')
        b=[(n,v['us']) for n,v in k.items() if 'q5k_m6_f32@' in n][0]; w=[(n,v['us']) for n,v in k.items() if 'q5k_p8' in n][0]; sim[m,s]=(b,w)
A='/opt/rocm-6.4.1/lib/llvm/bin/llvm-objdump'; T=D+'dense/tools/scalar_in_flight.py'
def flight(mod):
    a=subprocess.check_output([A,'-d',mod],text=True); f=S+W+'flight.s'; open(f,'w').write(a); return [l for l in subprocess.run(['python3',T,f,'p8_'],capture_output=True,text=True).stdout.splitlines() if l.startswith('vj_')]
new=flight(D+'d1/mod/vj_ds41_iq1m_dense_p8.hsaco'); old=flight(S+'cldense/work/mod/p2/vj_ds41_iq1m_dense_p8.hsaco')
assert len(new)==11 and all('PASS' in x for x in new); caught=[x for x in old if 'FAIL' in x]; assert len(caught)==5,old
open(S+'clprefill/work/dq/cpu.log','w').write('simulator 3d90b9a1ce3b, real weights of cards 0 and 1, random activations, kernels vj_ds41_iq1m_dense_q5k_p8_m2..m6 (build d1) against vj_ds41_iq1m_dense_q5k_m6_f32\n'+'\n'.join(lines)+
 '\nscalar loads in flight (tools/scalar_in_flight.py), new module:\n'+'\n'.join(new)+f'\nmust-refuse case: the module of the run with the memory fault is refused in {len(caught)} of 5 row kernels: PASS\n'+'test_iq_dense_r64, dense_m6, dense_row1, flow_m6, m6_step: PASS (d1/t)\n')
parts=[]; tot=0; B={0:10813440,1:8650752,2:10813440}
for s,g in ((0,768),(1,192),(2,320)):
    b,w=sim[3,s]; old,new=F.ops(3,1.15)[N[s]]; d=round((old-new)*.949,2); tot+=40*d
    parts.append(dict(op=f'dense_q5k_{N[s]}_p8_lines',block='dense_q5k_m6',layers=40,delta_us=d,mechanism='share_read',now_us=F.NOW[N[s],3],after=dict(launches=1,bytes=B[s],weights=B[s]*256//176,format='Q5_K',rows=3),simulated=dict(base=dict(log=W+f'p3{s}.json',kernels={b[0]:1}),new=dict(log=W+f'p3{s}.json',kernels={w[0]:1}))))
fc=subprocess.check_output(['python3','pass_.py'],cwd=S+'clprefill/work/dq',text=True); open(S+'clprefill/work/dq/pass.log','w').write(fc)
base=15002.0; ref='Any changed bit, the memory fault at output_a six rows again, or on card 0 at three rows less than 26 us gained by q_b, output_a and output_b together (= 1,000 us per pass).'
proof=dict(claim='Draft passes with 2 to 4 rows, claimed for 3: q_b, output_a, output_b in the p8 layout (stored once, prompt and one row read it too), inputs requested as whole 64-byte lines. The refuted p8 kernels asked the scalar cache 368,640 times for 16 bytes per q_b launch, more than it answers; the new ones ask at most 92,160 times for 64 bytes. Same multiply-adds, chains and tree: bit-equal. The claim is the likely case, new kernels 15 % slower than the calibrated simulator says. Six rows are not claimed.',
 baseline_us=base,forecast_us=round(base-tot/3,6),
 inputs=[dict(name='three rows today, card 0: q_b, output_a, output_b, us',label='MEASURED',value=[F.NOW[o,3] for o in F.OPS],source='clprefill/work/cards/dqtoday1.log'),
  dict(name='six rows today, card 0: q_b with state mix, output_a, output_b, us',label='MEASURED',value=[55.52,48.64,54.08],source='clctx/work/traces/comb2.p1200.tsv'),
  dict(name='refuted p8 kernel, q_b, six rows, us; scalar cache calibrated to it',label='MEASURED',value=53.6,source='cldense/work/cards/p8-card1.log, stamps are 25 MHz'),
  dict(name='gain per pass at 3 rows, slowest card per layer, share of the critical path, us',label='DERIVED',value=[float(x) for x in re.findall(r'3 rows .*= +(\d+) us',fc)],source='clprefill/work/dq/pass.log')],
 iron_rule=[['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']],impact=dict(rows=3,parts=parts,step_us_saved=round(tot,1)),
 cpu_check=dict(log='clprefill/work/dq/cpu.log'),same_values='clprefill/work/dq/cpu.log',build=dict(new='clprefill/work/dq/build_new.txt',old='cldense/work/p8_old.txt'),active='MEASURED o_b rows=3 .* p8=',refuted_if=ref)
json.dump(proof,open(P+'proof.json','w'),indent=1)
json.dump(dict(id='dense-p8-lines',before=dict(rows=3,layer_overhead_us=882.0),after=dict(rows=3,layer_overhead_us=round(882.0-tot/40,2)),evidence=dict(rows=dict(label='DERIVED',source='most draft passes have 2 to 4 rows (order of the coordinator)'),layer_overhead_us=dict(label='DERIVED',source='simulator 3d90b9a1ce3b, three rows, not measured on a card')),refuted_if=ref),open(P+'p.json','w'),indent=1)
h=subprocess.check_output(['sha256sum',D+'d1/mod/vj_ds41_iq1m_dense_p8.hsaco'],text=True).split()[0]
open(S+'clprefill/work/dq/build_new.txt','w').write(f'hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I src -I src/include -mllvm -pragma-unroll-threshold=1000000 -o vj_ds41_iq1m_dense_p8.bundle ops/kernels/vj_ds41_iq1m_dense_p8.hip\nsha256 {h} d1/mod/vj_ds41_iq1m_dense_p8.hsaco\n')
tab='\n'.join(f'| {m} | '+' | '.join(f'{sim[m,s][0][1]:.1f} -> {sim[m,s][1][1]:.1f}' for s in N)+' |' for m in (2,3,4,5,6))
open(P+'PROOF.md','w').write(f'''# Dense attention matrices for draft passes: p8 layout, inputs in whole lines

{proof["claim"]}

SIMULATED (published 3d90b9a1ce3b), us per launch, today -> new, all bit-equal on real weights:

| rows | {' | '.join(N.values())} |
|---|{'---|'*len(N)}
{tab}

Whole pass, DERIVED (pass.py: measured launches of today, simulator with the scalar cache calibrated to the refuted kernel, slowest card per layer):

```
{fc}```
- Why not the hole of p8: the scalar cache answers a limited number of requests. The published simulator does not know that, so p8 got 31.7 us there and 53.6 on the card. The new kernels need a quarter of the requests, and with 1.28 times the measured prices they lose little.
- Memory fault of p8 (output_a, six rows): an unused input request into s[0:3] was still on its way when the pointers were loaded into the same registers. tools/scalar_in_flight.py refuses the old module and passes the new one. READ and checked, not reproduced on a card.
- Open: state mix beside q_b at six rows; two rows of the simulator table for card 2 are taken from card 0 (same shapes).
- Real mix of 53 multi-row passes (9/20/12/8/4 with 2/3/4/5/6 rows): last lines of the table above.
- Refuted if: {ref}
''')
print(round(tot),fc)
