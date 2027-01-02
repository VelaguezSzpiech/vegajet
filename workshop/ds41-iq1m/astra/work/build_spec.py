"""Draft only. Run from astra/work with python3 -B build_spec.py."""
from pathlib import Path
import hashlib, json, math, re, sys
root=Path('../../gate/math_engine').resolve()
sys.path.insert(0,str(root/'tools'))
import build_qwen4_spec as builder
from engine.offload_model import simulate_offload
load=lambda name: json.loads((root/'specs'/name).read_text())
proxy=load('models/ds41_giga_fitq_tp3.json')
a=proxy['architecture']
file=Path('../../meta/iq1m_allocation.txt')
name='ds41_iq1m_tp3'
# Allocation gives names/types only; logical dims from unpruned 1214 architecture.
dims=dict(output=[5120,129280],token_embd=[5120,129280],output_norm=[5120],
 attn_kv=[5120,512],attn_kv_a_norm=[512],attn_norm=[5120],attn_output_a=[4096,1024,8],
 attn_output_b=[8192,5120],attn_q_a=[5120,1280],attn_q_a_norm=[1280],attn_q_b=[1280,32768],
 attn_sinks=[64],engram_gate=[5120,4],engram_kv=[6144,25600],exp_probs_b=[384],exp_probs_b_vl=[384],
 ffn_gate_inp=[5120,384],ffn_norm=[5120],attn_compressor_gate=[5120,512],attn_compressor_kv=[5120,512],
 attn_compressor_norm=[512])
dims.update({'indexer.attn_k':[512,128],'indexer.attn_q_b':[1280,4096],'indexer.k_norm':[128],'indexer.proj':[5120,32]})
for m in ('ffn','attn'):
    dims.update({f'hc_{m}_base':[24],f'hc_{m}_scale':[3],f'hc_{m}_fn':[20480,24]})
for m in ('gate','up','down'):
    d=[2304,5120] if m=='down' else [5120,2304]
    dims[f'ffn_{m}_shexp']=d
    dims[f'ffn_{m}_exps']=d+[384]
bits16=dict(IQ1_S=25,IQ1_M=28,IQ2_XXS=33,IQ2_XS=37,IQ2_S=41,Q5_K=88,Q8_0=136,BF16=256,F32=512)
rows=[]
for line in file.read_text().splitlines():
    if not line or line.startswith('#'): continue
    tensor,kind=line.split(': ')
    local=re.sub(r'^blk\.\d+\.','',tensor).rsplit('.',1)[0]
    if local=='per_layer_token_embd': continue # external FP8 instead
    d=dims[local]
    size=math.prod(d)*bits16[kind]
    assert size%128==0
    rows.append((tensor,kind,d,size//128))
assert len(rows)==1042
cfg=dict(num_hidden_layers=40,num_experts=384,num_experts_per_tok=6,num_attention_heads=64,num_key_value_heads=1,
         hidden_size=5120,moe_intermediate_size=2304,shared_expert_intermediate_size=2304,vocab_size=129280,max_position_embeddings=1048576)
rules=[('_exps','routed-expert','routed','hidden'),('_shexp','shared-expert','shared-expert','shared'),
       ('gate_inp|exp_probs','router','router','none'),('norm|sinks|^hc_|^engram_gate','norm','norm','none'),
       ('token_embd','dense','embed','vocab'),('^output\\.','dense','head','vocab'),
       ('attn_output_|^attn_q_b','dense','attn','heads'),('engram_kv','dense','engram','hidden'),
       ('.*','dense','attn','none')]
source=dict(kind='allocation',path=file.name,table_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            dimensions='DERIVED from 1214 GGUF headers (meta/gguf_dense.py, shards 2 and 3, metadata only, unverified); extrapolated across remaining layers',arch='deepseek_v41')
model,plan=builder.build(rows,cfg,name,source,rules,ctx=1048576)
model['architecture'].update(a)
model['external_tables']=[{k:v for k,v in x.items() if k!='mirror'} for x in proxy['external_tables']]
model['serving_config'].update(sharding_layout='TP3 hot 3/3/3; cold even/odd expert 4/2/3 or 3/2/4 blocks of 256',ngram_tables='external official FP8 1214')
model['prune_summary']['layers_present']=40
per=model['prune_summary']['bytes_per_routed_expert_full_per_layer']
assert model['active_bytes_per_step']['M1']['routed_active_full_bytes']==sum(per)*6
assert sum(per)*384==model['totals']['by_role']['routed-expert']['bytes']
for m in (5,6):
    row=dict(model['active_bytes_per_step']['M1'])
    u=384*(1-(1-6/384)**m); full=round(u*sum(per)); card=round(full/3); total=card+row['dense_per_gpu_bytes']
    row.update(m_tokens=m,expected_unique_experts_per_layer_avg=round(u,3),expected_unique_experts_total_40l=round(u*40,3),
               routed_active_full_bytes=full,routed_active_per_gpu_bytes=card,total_active_per_gpu_bytes=total,
               bytes_per_token_per_gpu=total//m,total_active_per_gpu_gb=round(total/1e9,4),total_active_per_gpu_gib=round(total/2**30,4))
    model['active_bytes_per_step'][f'M{m}']=row
plan.update(source='build_spec.py; '+file.name,scope='DERIVED pre-offload weights. offload_model subtracts cold bytes once. Excludes KV, draft, scratch and staging. Not an admission plan.')
ram=dict(spec_id=name,schema_version=1,spec_type='ram_tier',source='COMMON UPDATE 3 main/work/bw MEASURED SDMA ROCr 7.27 MB blocks, no compute',
         h2d_gbs=[14.06,7.16,14.07],aggregate_gbs=35.29,one_expert_us=[519,1017,518],measured_pool_gib=38,pool_init_s=109,
         minimum_free_gib=10,swap_bytes=0,expert_bytes_by_layer=per,slot_bytes_max=[max(per)*i//9 for i in [4,2,4]],
         warning='A single bandwidth number hides the cut penalty: 35.29 GB/s ideal only. DERIVED 32.22 balanced pairs, ~31.64 single, before launch and interference.',
         cuts=[])
for split in ([4,2,3],[3,2,4],[7,4,7]):
    ram['cuts'].append(dict(blocks=split,derived_gbs=min(b*sum(split)/s for b,s in zip(ram['h2d_gbs'],split))))
plan['ram_tier']=ram
# offload_model uses a single aggregate H2D scalar despite the field name. Provide
# review-only candidate, never overwrite the sealed host. D2H is NOT measured.
host=load('hw/host_cpu_ram_pcie.json')
host['pcie'].update(h2d_gbs_per_card=32.22,notes='DERIVED balanced alternating cuts for offload_model single divisor, NOT per card. '+ram['warning'])
host['system_ram']['usable_offload_bytes']=38<<30
for role,obj in [('models',model),('plans',plan),('ram',ram),('hw',host)]:
    out=Path('spec')/role/(obj['spec_id']+'.json'); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
print('DERIVED',model['totals']['total_gb'],sum(per)*384,sum(per)*6,plan['ranks'])
for mode in ('pcie_stream','cpu_moe'):
    r=simulate_offload(load('hw/3x_mi50_gfx906.json'),host,dict(model,resident_ledger=plan),mode,.32)
    print(mode,r['ok'],r['memory']['ram_used_gib'],r['memory']['vram_used_gib_per_gpu'],r['bottleneck_resources_ms'])
