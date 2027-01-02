import json,pathlib,subprocess,os
slug='attn-mid-radix'; p=pathlib.Path('../src/proofs')/slug; p.mkdir(exist_ok=True)
ref='L20 at 32767 saves less than 400 us on idx_select, slower end to end at 17001 or 32767, or any changed pick or mask'
prop=dict(id=slug,before=dict(layer_overhead_us=549.2+515.84/40),after=dict(layer_overhead_us=549.2+115.84/40),evidence=dict(layer_overhead_us=dict(label='DERIVED',source='UPDATE 28f plus one isolated L20 select t47/idx48.log; PROOF.md')),refuted_if=ref)
(p/'p.json').write_text(json.dumps(prop,indent=2)+'\n')
cmd=['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']
r=json.loads(subprocess.check_output([os.path.abspath('../../gate/math_engine/iron-rule'),*cmd],cwd=p,text=True));print(r)
proof=dict(claim='Existing mask-producing radix for midlength index, isolate one L20 selector at 32767 on sealed token',baseline_us=r['baseline_us'],forecast_us=r['forecast_us'],inputs=[dict(name='base_us',value=549.2,label='MEASURED',source='UPDATE 28f')]+[dict(name=f'L20_select_{n}_us',value=t,label='MEASURED',source='main/work/t47/idx48.log L20 idx_select') for n,t in [(17001,274.08),(32767,515.84),(32768,58.4)]],iron_rule=[cmd],refuted_if=ref)
(p/'proof.json').write_text(json.dumps(proof,indent=2)+'\n')
(p/'PROOF.md').write_text('''# Midlength unmasked selections (no packing)

MEASURED t47/idx48.log 17001, 32767, 32768 rows L20 idx_select 274.08, 515.84, 58.40 us; L2 190.24, 345.12, 61.12. Last row count uses radix. DERIVED sensitivity for L20 at 32767 only: if radix including byte mask costs 115.84 us (57.44 us above the neighboring direct-list result) the saving is 400 us. Price isolated 515.84 to 115.84 over 40 layers on UPDATE 28f overhead 549.2. No gain claimed for other sites or 1M. No assumption of benefit from simultaneous L2 and L20 at these lengths. Match SHORT_WAVE=1 both sides.

When radix enabled, 16384 < a.n < pack_min and b.flags <= 1, use existing enqueue_radix(b) instead of single group select. Exactly one extra candidate problem at L20. There are always at least 2049 candidate blocks so the 2048th threshold exists. 128+16 stripes at most. Four hist + digit passes, count, emit (+9 launches same queue; included above). Four 144*256*4 B hist writes and reads plus six scans of at most 128 KiB twice and 32767 mask bytes = 2785279 B before caching plus prefixes and output IDs. No exchange or link change. Keep pack_min, direct-list guard, split_min and flags==2 untouched. Consumers still read original mask. No compact overlap (a.n <= 16384 there). Workspace as for full length, at ED+32768. Test byte masks and exact picks at endpoints, partial final blocks and ties.
''')
