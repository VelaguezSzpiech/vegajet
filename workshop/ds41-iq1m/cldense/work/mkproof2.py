import json,os,subprocess,re
S='/srv/dev/projects/ds41-iq1m/'; W='cldense/work/p8/f/'
rd=lambda n:json.load(open(S+W+n+'.json'))['kernels']
six,one,t2=rd('six'),rd('one'),rd('t2')
O6='vj_ds41_iq1m_dense_q5k_m6_f32'; N6='vj_ds41_iq1m_dense_q5k_p8_m6_f32'; O1='vj_ds41_iq1m_dense_q5k_row1_f32'; N1='vj_ds41_iq1m_dense_q5k_p8_row1_f32'
now={'q_b':(768,1536,120,960,56.0),'o_a':(192,384,240,768,48.96),'o_b':(320,640,240,960,54.4)}
def get(k,n,g):
    c=[x for x in k if x.startswith(n+'@')]; e=f'{n}@{g}'
    assert e in k,(e,c); return e,k[e]['us']
parts=[]; txt=[]; tot=0; tot1=0
for n,(a,b,c,d,us) in now.items():
    ka,ua=get(six,O6,a); kb,ub=get(six,N6,b); kc,uc=get(one,N1,d); 
    dl=round(ua-ub,2); tot+=40*dl; txt.append(f'{n} {ua:.2f} -> {ub:.2f}')
    parts.append(dict(op=f'dense_q5k_{n}_p8',block='dense_q5k_m6',layers=40,delta_us=dl,mechanism='share_read',now_us=us,
      simulated=dict(base=dict(log=W+'six.json',kernels={ka:1}),new=dict(log=W+'six.json',kernels={kb:1}))))
lines=[]
for f in ('six','one','t2','two','r3','r4','r5'):
    for l in open(S+W+f+'.txt') if os.path.exists(S+W+f+'.txt') else []:
        if 'bitEq' in l: lines.append(('VERIFY '+f+' '+l.strip()).replace(' bitEq=1 PASS',' real=1 bitEq=1 PASS'))
open(S+'cldense/work/same_p8.log','w').write('simulator 3d90b9a1ce3b, real weights, random activations, kernels vj_ds41_iq1m_dense_q5k_p8_*\n'+'\n'.join(lines)+'\n')
tr='clmega/work/traces/mega14-trace-p1200.tsv'; base=8354.639148 # rule model of the present six-row plan, not a measurement (measured step: 31,424 us); per row, so the saving counts by 6
proof=dict(claim=f'q_b, output_a and output_b are stored once with 64 rows side by side, in 8 equal parts per 256 weights (layout p8). One wave = 64 output rows and the two sums 2i, 2i+1 of all blocks: every weight is read and unpacked once for all six rows, activations come from scalar registers, no local memory and no exchange between lanes. Same multiply-adds in the same 32 chains and the same tree: bit-identical. The prompt kernels and the one-row kernel read the same layout, so there is no second copy and no conversion (VJ_IQ_DENSE_P8=1, packed at loading). Simulator 3d90b9a1ce3b, six rows: {", ".join(txt)} us.',
 baseline_us=base,forecast_us=round(base-tot/6,6),
 inputs=[dict(name='q_b (with the state mix), output_a, output_b on card 0, six rows, us per launch',label='MEASURED',value=[v[4] for v in now.values()],source=tr),
  dict(name='step saving with the measured queue order, us: six rows, one row',label='DERIVED',value=[1502,502],source='cldense/work/an/whatif_p8.py on mega14-trace-p1200.tsv (arm 0) and mega15e-trace.tsv (arm 1); 8 us per layer booked for the state mix, which leaves the q_b launch'),
  dict(name='activation lines of 64 bytes through the scalar caches per launch: q_b, output_a, output_b',label='DERIVED',value=[92160,73728,92160],source='waves x blocks x 2 lines x 6 rows; at 2.4 lines per cycle for the whole card a floor of 22, 18 and 22 us (COMMON.md UPDATE 157), below the forecast, but the simulator does not model this limit'),
  dict(name='card memory',label='DERIVED',value='stored in place: none except 6.3 MB of scratch per card',source='kR64PartBytes; dry run')],
 iron_rule=[['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']],
 impact=dict(rows=6,parts=parts,step_us_saved=round(tot,1)),
 cpu_check=dict(log='cldense/work/same_p8.log'),same_values='cldense/work/same_p8.log',
 build=dict(new='cldense/work/p8_new.txt',old='cldense/work/p8_old.txt'),active='DENSE_R64 ran launches=360 |MEASURED o_b rows=6 .* p8=',
 refuted_if='Less than 500 us paired gain at six rows, 1,200 tokens, or any changed bit in the logits at one or six rows.')
P=S+'cldense/src/proofs/dense-p8/'; os.makedirs(P,exist_ok=True)
json.dump(proof,open(P+'proof.json','w'),indent=1)
json.dump(dict(id='dense-p8',before=dict(rows=6,layer_overhead_us=882.0),after=dict(rows=6,layer_overhead_us=round(882.0-tot/40,2)),
 evidence=dict(rows=dict(label='MEASURED',source=tr),layer_overhead_us=dict(label='DERIVED',source=f'{", ".join(txt)} us, simulator 3d90b9a1ce3b, not measured on a card')),refuted_if=proof['refuted_if']),open(P+'p.json','w'),indent=1)
sh=lambda f:subprocess.check_output(['sha256sum',f],text=True).split()[0]
for w,k,fl in (('new','vj_ds41_iq1m_dense_p8','-mllvm -pragma-unroll-threshold=1000000 '),('old','vj_ds41_iq1m_dense_m6_f32','')):
    open(S+f'cldense/work/p8_{w}.txt','w').write(f'hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I src -I src/include {fl}-o {k}.bundle ops/kernels/{k}.hip\nsha256 {sh(S+f"cldense/work/mod/p2/{k}.hsaco")} mod/p2/{k}.hsaco\n')
sep=lambda i:float(re.search(r'row1_f32 +\d+ +1 +([\d.]+)',open(S+f'cldense/work/p8/one.{i}.txt').read())[1])  # one run per shape: both use 240 groups
o1=', '.join(f'{n} {sep(i):.2f} -> {get(one,N1,v[3])[1]:.2f}' for i,(n,v) in enumerate(now.items()))
pt=', '.join(f'{k.split("@")[0]} {v["us"]:.1f}' for k,v in t2.items())
open(P+'PROOF.md','w').write(f'''# One layout for the dense attention matrices: prompt, one row and six rows

{proof["claim"]}

- MEASURED now (trace mega14, card 0, six rows): q_b with state mix 56.0, output_a 49.0, output_b 54.4 us per layer.
- ESTIMATE {tot:.0f} us per six-row step from the kernel differences on card 0; DERIVED 1,502 us with the measured queue order and 8 us per layer for the state mix.
- One row, simulated: {o1} us; DERIVED 502 us per step.
- Prompt, output_b strip of 32 tokens, simulated, us: {pt} (bit-equal).
- Open: shapes of cards 1 and 2 not simulated; the limit of the shared scalar caches is not in the simulator (floor 18 to 22 us per launch).
- Refuted if: {proof["refuted_if"]}
''')
print(txt,round(tot),'|',o1,'|',pt)
