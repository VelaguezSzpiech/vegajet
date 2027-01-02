import json,sys,hashlib,pathlib
root=pathlib.Path('../../gate/math_engine')
for kind in ('gu','down'):
 gu=kind=='gu'; name='vj_dfly2_q2_'+kind
 # Budget all three draft layers at max 896-wide shard, no routed reuse.
 hidden=104 if gu else 88
 n=(2 if gu else 1)*3*5120*896
 k=dict(name=name,abi=dict(kernarg_bytes=hidden+256,hidden_block_count_x_offset=hidden),vgpr=48,sgpr=96,lds_bytes=2048 if gu else 1024,dynamic_lds_bytes=0,text_bytes=16000,vgpr_spill_count=0,sgpr_spill_count=0,private_segment_fixed_size=0,uses_dynamic_stack=False,dispatches=3,block_size=256,grid=336 if gu else 480,active_wgs=336 if gu else 480,hbm_bytes=int(n*(18*18/64+6*34/32))+8000000,ops_dp4a=n*24*2,flops_fp16=0,flops_fp32=n*4,bar0_bytes=0,bar0_syncs=0,delta_ms=0)
 p=dict(schema_version='2.0',id=name,title='Draft-only B6 '+kind+' static feasibility; no kernel time credit',workload='code64',scope='step',expected_step_ms_delta=0,expected_accepted=4.8,expected_dispatch_delta=0,claims=dict(min_speedup=1,max_dispatch_delta=0),kernels=[k])
 if len(sys.argv)>1:
  for key,path in [('hw',root/'specs/hw/3x_mi50_gfx906.json'),('hsaco',pathlib.Path(kind+'.hsaco'))]:p[key+'_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
 pathlib.Path('../src/proofs/ram-draft/'+kind+'.json').write_text(json.dumps(p,indent=2)+'\n')
