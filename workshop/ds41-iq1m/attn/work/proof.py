import json,sys,subprocess,pathlib,os
slug,delta,us,claim,why=sys.argv[1:]
p=pathlib.Path('../src/proofs')/slug;p.mkdir(exist_ok=True)
ref=f'long MRI gain below {delta} us/layer averaged over all layers, no matched token gain, or failed parity (same inputs and next-token loss)'
prop=dict(id=slug,before=dict(layer_overhead_us=549.2),after=dict(layer_overhead_us=round(549.2-float(delta),6)),evidence=dict(layer_overhead_us=dict(label='DERIVED',source='UPDATE 28f, 28d and PROOF.md, sensitivity only')),refuted_if=ref)
(p/'p.json').write_text(json.dumps(prop,indent=2)+'\n')
cmd=['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']
r=subprocess.check_output([os.path.abspath('../../gate/math_engine/iron-rule'),*cmd],cwd=p,text=True);print(r)
vals=[json.loads(r)[k] for k in ('baseline_us','forecast_us')]
proof=dict(claim=claim+'; conditional raw token sensitivity, sealed RAM scenario',baseline_us=vals[0],forecast_us=vals[1],inputs=[dict(name=k,value=v,label='MEASURED',source='COMMON UPDATE 28f/28d hs42') for k,v in [('overhead_us',549.2),('target_block_us',float(us))]],iron_rule=[cmd],refuted_if=ref)
(p/'proof.json').write_text(json.dumps(proof,indent=2)+'\n')
(p/'PROOF.md').write_text(f'# {claim}\n\nMEASURED hs42 rank 0 {us} us/layer (UPDATE 28d). DERIVED conditional sensitivity, not a measured gain. {why}\n\nNo added dispatch, exchange, RAM or HBM payload. Same sealed link and miss terms both sides. Overhead {549.2} - {delta} = {prop["after"]["layer_overhead_us"]} us/layer, times 40 in ram-prove. The tool does not model instruction scheduling. Do not stack with trials on the same block.\n')
