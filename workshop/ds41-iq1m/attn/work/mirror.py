import json,pathlib,subprocess,os
slug='attn-mirror'; p=pathlib.Path('../src/proofs')/slug; p.mkdir(exist_ok=True)
ref='L20 at 1M loses any score bit or pick, saves less than 90 us vs hs42 or distributed index regresses'
prop=dict(id=slug,before=dict(layer_overhead_us=549.2+994/40),after=dict(layer_overhead_us=549.2+904/40),evidence=dict(layer_overhead_us=dict(label='DERIVED',source='UPDATE 28f plus isolated UPDATE 28a L20 score; PROOF.md')),refuted_if=ref)
(p/'p.json').write_text(json.dumps(prop,indent=2)+'\n')
cmd=['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']
r=json.loads(subprocess.check_output([os.path.abspath('../../gate/math_engine/iron-rule'),*cmd],cwd=p,text=True));print(r)
proof=dict(claim='Distributed L20 full-length score isolated on sealed token: fuse reduction into DPP adds',baseline_us=r['baseline_us'],forecast_us=r['forecast_us'],inputs=[dict(name='base_us',value=549.2,label='MEASURED',source='UPDATE 28f'),dict(name='score_us',value=994,label='MEASURED',source='UPDATE 28a')],iron_rule=[cmd],refuted_if=ref)
(p/'proof.json').write_text(json.dumps(proof,indent=2)+'\n')
(p/'PROOF.md').write_text('''# Octet DPP adds with a half-row mirror

MEASURED overhead 549.2 us/layer (UPDATE 28f); L20 score 994 us at 1M (UPDATE 28a). DERIVED isolate one full-length site like attn-index: before 549.2+994/40, after 549.2+904/40 per layer, times 40 in ram-prove. Not a forecast of the whole 1M engine. Keep the two 8192 B stripes and their publication/reuse barriers, 349440/349440/349696 rows * (68 B key + 4 B score), same 16 KiB query per 32 keys, two ~1.4 MB peer returns (~204 us x8 link at 6.85 GB/s), no added launch or exchange. No extra work credited on other sites.

MEASURED static gfx906 attn-index inner loop at 2B44..2C1C: 16 MAC, four DPP moves, three adds, three output arithmetic and one address VALU. Fuse xor1 and xor2 into adds; all four finite sums of a quad are then equal because only operand order differs. The half-row mirror thus supplies the other quad without a second permutation. Fuse this last add too. DERIVED 4/27 VALU reduction requires at least 90*27/4=607.5 us of score time to track that issue change or the inherited occupancy improvement. Conditional only: DPP hazards can eat the gain. Compare to attn-index separately, never stack these proposals. Preserve each rounded head term and serial order. No barriers removed.
''')
