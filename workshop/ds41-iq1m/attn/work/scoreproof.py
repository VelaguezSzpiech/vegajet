import json,pathlib,subprocess,os
slug='attn-bank'; p=pathlib.Path('../src/proofs')/slug; p.mkdir(exist_ok=True)
ref='Last five distributed L20 score stamps average above 685.248 us, no index gain or different score bits/masks/picks'
prop=dict(id=slug,before=dict(layer_overhead_us=549.2+745.248/40),after=dict(layer_overhead_us=549.2+685.248/40),evidence=dict(layer_overhead_us=dict(label='DERIVED',source='UPDATE 28f plus one isolated L20 score t47/idx48.log; PROOF.md')),refuted_if=ref)
(p/'p.json').write_text(json.dumps(prop,indent=2)+'\n')
cmd=['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']
r=json.loads(subprocess.check_output([os.path.abspath('../../gate/math_engine/iron-rule'),*cmd],cwd=p,text=True));print(r)
proof=dict(claim='Wave-resident bank of 32 head coefficients, isolate distributed L20 1M score on sealed token',baseline_us=r['baseline_us'],forecast_us=r['forecast_us'],inputs=[dict(name='base_us',value=549.2,label='MEASURED',source='UPDATE 28f'),dict(name='score_us',value=745.248,label='MEASURED',source='main/work/t47/idx48.log last five L20 score stamps')],iron_rule=[cmd],refuted_if=ref)
(p/'proof.json').write_text(json.dumps(proof,indent=2)+'\n')
(p/'PROOF.md').write_text('''# One wave register for all 32 head weights

MEASURED t47/idx48.log last five L20 idx_score 736.64,747.68,750.72,745.60,745.60 us, mean 745.248. Recalibrate attn-index: UPDATE 28a 994 -> 745 instead of 874, so use actual new stamp not the earlier occupancy model. Price 745.248 -> 685.248 over 40 layers on UPDATE 28f overhead 549.2. No stacking with other score trials or credit for selector, gather or other layers. Match SHORT_WAVE=1 both sides.

DERIVED hs49 ISA 2B48 scalar weight load per head mixes SMEM and LDS and forces a complete lgkm drain at 2B6C. Instead load lanes 0..31 (and duplicate in 32..63) once into a VGPR and broadcast with readlane. 32 scalar requests -> one coalesced wave request (128 unique bytes; allow two copies = 256 bytes per wave vs 128, <=5.6 MB extra per rank, same 128 B working set). No new barriers; every wave complete even for padded rows. Same 349440/349440/349696 keys of 68 B each, 16 KiB query per 32, four output bytes/key, unchanged launches and exchanges. X8 peer return 349440*4/6850=204 us, no credit. A 60 us sensitivity needs 60/(745.248-204)/(31/32)=11.45% of non-return time exposed to scalar weight access and induction net of the new readlane. A warm scalar cache or loss of occupancy can refute this. No change to FP32 order, no new activation precision.
''')
