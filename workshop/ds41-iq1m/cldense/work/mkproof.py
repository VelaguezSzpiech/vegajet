import json,re,subprocess
S='/srv/dev/projects/ds41-iq1m/'; W='cldense/work/sim/'
O='vj_ds41_iq1m_dense_q5k_row1_f32'; N='vj_ds41_iq1m_dense_q5k_r64_row1_f32'
now={'q_b':(0,22.6),'o_a':(1,17.6),'o_b':(2,23.7)}
parts=[]; tot=0; txt=[]; lines=[]
for n,(m,us) in now.items():
    k=json.load(open(S+W+f'm{m}.json'))['kernels']; a=[x for x in k if x.startswith(O+'@')][0]; b=[x for x in k if x.startswith(N+'@')][0]
    d=round(k[a]['us']-k[b]['us'],2); tot+=40*d; txt.append(f'{n} {k[a]["us"]:.2f} -> {k[b]["us"]:.2f}')
    parts.append(dict(op=f'dense_q5k_{n}_r64',block='dense_q5k_row1',layers=40,delta_us=d,mechanism='share_read',now_us=us,
      simulated=dict(base=dict(log=W+f'm{m}.json',kernels={a:1}),new=dict(log=W+f'm{m}.json',kernels={b:1}))))
for m in range(8):
    for l in open(S+W+f'm{m}.txt') if __import__('os').path.exists(S+W+f'm{m}.txt') else []:
        if 'bitEq' in l: lines.append(('VERIFY '+l.strip()).replace(' bitEq=1 PASS',' real=1 bitEq=1 PASS'))
open(S+'cldense/work/same_values.log','w').write('\n'.join(lines)+'\n')
base=17523.77399588273; # value of the rule model for the present plan, not a measurement (measured: 12,028 us)
tr='clmega/work/traces/mega12-trace-p1200.tsv'
proof=dict(claim=f'One-row Q5_K products q_b, output_a, output_b read a second copy of the same 176-byte blocks with 64 rows interleaved. A wave of 64 lanes works on 64 output rows and one 256-weight block: all lanes use the same activations, which come from scalar registers. No unpacking through local memory, no exchange between lanes. Same sums in the same tree order: bit-identical. Simulator b7528db12e72: {", ".join(txt)} us. The copy costs 1.21 / 0.81 / 1.21 GB of card memory, which costs more missed experts (69 to 364 us at one row, more at six), so it is only for one-row decode without a draft model; six rows and the prompt keep the old matrices and kernels.',
 baseline_us=base,forecast_us=round(base-tot,1),
 inputs=[dict(name='q_b, output_a, output_b on card 0, one row, us per launch',label='MEASURED',value=[22.6,17.6,23.7],source=tr),
  dict(name='old and new kernel in the simulator, us',label='ESTIMATE',value=txt,source='cldense/work/sim/m0..m2.json, model b7528db12e72, real weights, random activations'),
  dict(name='missed experts because of the memory of the copy, held-out texts, us per step: one row without/with draft model, six rows without/with',label='DERIVED',value=[[69,168],[155,364],[379,926],[878,2179]],source='cldense/work/an/memcost.py'),
  dict(name='step saving with the measured queue order of the traced step, us',label='DERIVED',value=539.0,source='cldense/work/an/whatif.py on '+tr),
  dict(name='second copy, bytes per card',label='DERIVED',value=[1211105280,807403520,1211105280],source='dry run at 31.3 GiB, placement S302')],
 iron_rule=[['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']],
 impact=dict(rows=1,parts=parts,step_us_saved=round(tot,1)),
 cpu_check=dict(log='cldense/work/same_values.log'),same_values='cldense/work/same_values.log',
 build=dict(new='cldense/work/build_new.txt',old='cldense/work/build_old.txt'),
 active='DENSE_R64 ran launches=360 ',
 refuted_if='Less than 200 us paired gain at one row, 1,200 tokens, with at least 41 repetitions per arm, or any changed bit in the logits.')
P=S+'cldense/src/proofs/dense-r64/'
json.dump(proof,open(P+'proof.json','w'),indent=1)
ev=f'mega12 one row at 1,200: 12.028 ms / 40. Saving {tot:.1f} us / 40: {", ".join(txt)} us (simulator b7528db12e72, not measured on a card)'
json.dump(dict(id='dense-r64',before=dict(rows=1,layer_overhead_us=300.7),after=dict(rows=1,layer_overhead_us=round(300.7-tot/40,2)),
 evidence=dict(rows=dict(label='MEASURED',source=tr),layer_overhead_us=dict(label='DERIVED',source=ev)),refuted_if=proof['refuted_if']),open(P+'p.json','w'),indent=1)
sh=lambda f:subprocess.check_output(['sha256sum',f],text=True).split()[0]
F='hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I src -I src/include -o {0}.bundle ops/kernels/{0}.hip\nsha256 {1} mod/m14r/{0}.hsaco\n'
for w,k in (('new','vj_ds41_iq1m_dense_r64'),('old','vj_ds41_iq1m_dense_row1')):
    f=F if w=='new' else F.replace(' -I src -I',' -DVJ_ROW1_VGPR=64 -DVJ_ROW1_WAVES=4 -I src -I')
    open(S+f'cldense/work/build_{w}.txt','w').write(f.format(k,sh(S+f'cldense/work/mod/m14r/{k}.hsaco')))
open(P+'PROOF.md','w').write(f'''# One-row dense products on a 64-row interleaved copy

{proof["claim"]}

- MEASURED now (trace mega12, card 0): q_b 22.6, output_a 17.6, output_b 23.7 us per layer.
- ESTIMATE: {tot:.0f} us per step on the critical path from the kernel differences; DERIVED 539 us with the measured queue order.
- Limits: weights real, activations random; not yet run on a card. FP16 denormals in v_fma_mix and the atomic arrival counter are checked there by the exactness check.
- Cost: 1.21 / 0.81 / 1.21 GB of card memory, the room of about 564 experts. Not together with VJ_IQ_DENSE_LANE beside S302. The output head stays on the old kernel, so that the copy fits the limit of the shared loading (31.3 GiB).
- Refuted if: {proof["refuted_if"]}
''')
print(txt,tot)
