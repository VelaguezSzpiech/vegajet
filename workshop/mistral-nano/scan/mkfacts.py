import json,math,re,collections
S='/srv/dev-bulk/builds/m5n/scan/'
f=json.load(open(S+'facts.json')); z=json.load(open(S+'zscan.json')); n=json.load(open(S+'neurons.json'))
import csv
tab={x['name']:int(x['bytes']) for x in csv.DictReader(open('/srv/dev-bulk/builds/m5n/neon/work/inputs/gguf_tensors.tsv'),delimiter='\t')}
B={0:(1,4),8:(32,34),39:(32,17)}
pay={x['name']:math.prod(x['dims'])//B[x['type']][0]*B[x['type']][1] for x in z}
assert pay.keys()==tab.keys() and all((pay[k]+31)//32*32==tab[k] for k in pay), 'table differs by more than padding'
assert sum(pay.values())==f['tensor_bytes'] and not f['router_not_bf16'] and len(n)==29
g={t:[x for x in z if x['type']==t] for t in B}
avg=lambda xs:sum(x['zero_frac']*math.prod(x['dims']) for x in xs)/sum(math.prod(x['dims']) for x in xs)
gate=[k for k in pay if re.fullmatch(r'blk\.([0-9]|[1-3][0-9])\.ffn_gate_inp\.weight',k)]
trunk={k:v for k,v in n.items() if int(k)<40}
out=dict(
 file='NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf',file_bytes=f['file_bytes'],
 file_sha256='a350a65a5acf517b4cc999f956be6dec166e7642bdacb0c6abbf4dfd2e675193',header_sha256=f['header_sha256'],data_offset=f['data_offset'],
 tensors=f['tensors'],tensor_payload_bytes=f['tensor_bytes'],tensor_table_bytes_padded=sum(tab.values()),
 names_types_shapes_match_table=True,nonfinite_values=sum(x['bad'] for x in z),
 all_zero_tensors=[x['name'] for x in z if x['zero_frac']==1.0],experts_over_99pct_zero=sum(len(x['zero_experts']) for x in z),
 zero_fraction_mean={'MXFP4':round(avg(g[39]),6),'Q8_0':round(avg(g[8]),6),'F32':round(avg(g[0]),6)},
 all_zero_rows={x['name']:x['zero_rows'] for x in z if x['zero_rows']},
 dead_expert_neurons_per_block={k:n[k]['either'] for k in sorted(n,key=int)},expert_neurons_per_block=512*4096,
 dead_expert_neuron_fraction_all=round(sum(v['either'] for v in n.values())/(len(n)*512*4096),6),
 dead_expert_neuron_fraction_trunk=round(sum(v['either'] for v in trunk.values())/(len(trunk)*512*4096),6),
 f32_exact_bf16_tensors=f['f32_exact_bf16'],f32_not_bf16_tensors=f['f32_not_bf16'],f32_not_bf16_bytes=f['f32_not_bf16_bytes'],
 router_all_exact_bf16=True,trunk_router_f32_bytes=sum(pay[k] for k in gate),trunk_router_bf16_bytes=sum(pay[k] for k in gate)//2,
 note='Router replicated per card: storing it as bf16 is lossless and cuts M=1 bytes per card by trunk_router_bf16_bytes. active_bytes_per_step keeps the file format (F32).')
json.dump(out,open('/srv/dev-bulk/builds/m5n/neon/work/inputs/weight_facts.json','w'),indent=1,sort_keys=True)
print({k:v for k,v in out.items() if k not in('all_zero_rows',)})
