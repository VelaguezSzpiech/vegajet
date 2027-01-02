"""Build the sealed Iron Rule files of DeepSeek V4.1 Flash 1214 IQ1_M with RAM offload from the verified GGUF headers and measurements."""
import collections, glob, hashlib, json, math, re, struct, subprocess, sys
from pathlib import Path
R=Path('/srv/dev/projects/ds41-iq1m'); E=R/'gate/math_engine'; W=Path('/srv/ai/work/deepseek-v4.1-flash-1214-gsq-rco-iq1m'); N='ds41_iq1m_tp3'
assert (W/'VERIFIED').exists()
TYPE={0:(1,4,'F32'),30:(1,2,'BF16'),8:(32,34,'Q8_0'),16:(256,66,'IQ2_XXS'),17:(256,74,'IQ2_XS'),19:(256,50,'IQ1_S'),22:(256,82,'IQ2_S'),29:(256,56,'IQ1_M')}
def header(f):
    rd=lambda k: struct.unpack('<'+k,f.read(struct.calcsize(k)))[0]
    def s(): return f.read(rd('Q')).decode('utf8','replace')
    def val(t):
        if t==8: return s()
        if t==9:
            u=rd('I'); n=rd('Q'); return [val(u) for _ in range(n)]
        return rd({0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[t])
    assert f.read(4)==b'GGUF' and rd('I')==3
    nt,nk=rd('Q'),rd('Q')
    for _ in range(nk): s(); val(rd('I'))
    out=[]
    for _ in range(nt):
        name=s(); d=[rd('Q') for _ in range(rd('I'))]; t=rd('I'); rd('Q'); out.append((name,d,t))
    return out
T={}
for p in sorted(W.glob('DeepSeek*.gguf')):
    with open(p,'rb') as f:
        for n,d,t in header(f): assert n not in T; T[n]=(d,t)
kinds=collections.Counter(t for _,t in T.values())
q5=[t for t in kinds if t not in TYPE]; print('tensors',len(T),'types',dict(kinds),'not in table',q5)
per=[]
for l in range(40):
    b=0
    for m in ('gate','up','down'):
        d,t=T[f'blk.{l}.ffn_{m}_exps.weight']; blk,sz,_=TYPE[t]; assert d[-1]==384 and math.prod(d)%blk==0; b+=math.prod(d)//blk*sz
    assert b%384==0; per.append(b//384)
model=json.loads((R/'astra/work/spec/models'/(N+'.json')).read_text())
assert model['prune_summary']['bytes_per_routed_expert_full_per_layer']==per, 'draft sizes differ from the real files'
print('expert sizes of all 40 layers equal the real files; one token reads',6*sum(per),'B, all experts',384*sum(per))
log=(R/'main/work/start/start.log').read_text(); rows={int(m[1]):{k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',m[2])} for m in re.finditer(r'DERIVED rank=(\d) (dense=.*)',log)}
assert set(rows)=={0,1,2} and 'RAM IQ1M PASS' in log
dense=[rows[r]['dense'] for r in range(3)]; slots=[rows[r]['slots'] for r in range(3)]; ctx=[rows[r]['slab_incl_KV']-rows[r]['dense']-rows[r]['hot']-rows[r]['slots'] for r in range(3)]
assert rows[0]['hot']*3==275*sum(per)
for row in model['active_bytes_per_step'].values():   # the token table stays in host memory: only bytes that are on the cards
    row.update(dense_active_full_bytes=sum(dense),dense_per_gpu_bytes=max(dense)); tot=max(dense)+row['routed_active_per_gpu_bytes']
    row.update(total_active_per_gpu_bytes=tot,bytes_per_token_per_gpu=tot//row['m_tokens'],total_active_per_gpu_gb=round(tot/1e9,4),total_active_per_gpu_gib=round(tot/2**30,4))
model['source_pack'].update(dimensions='expert sizes checked against the headers of the sha256 verified GGUF shards; bytes on the cards from the real load',sha256sums_sha256=hashlib.sha256((W/'SHA256SUMS').read_bytes()).hexdigest())
plan=dict(hw_id='3x_mi50_gfx906',schema_version=1,spec_id=N,spec_type='resident_plan',source='main/work/start/start.log, real load 2026-12-23, 275 of 384 experts per layer on the cards, 1M context',
  scope='MEASURED load; draft head not included',ranks=[dict(rank=r,cap=rows[r]['cap'],outside_bytes=0,reserve=rows[r]['external'],rx_capacity=0,used=rows[r]['total']) for r in range(3)])
fit=json.loads((R/'main/work/iron/fit.json').read_text())
# One FFN layer measured on the cards (verify4.log part E, IQ1_S, 4 resident + 2 cached RAM experts + shared): what is not a memory read is overhead.
m=re.search(r'TP3-FFN FP32-ref .*?async-par=([\d.]+)',(R/'main/work/kv/verify4.log').read_text()); q=re.search(r'TP3-FFN Q8-fast .*?async-par=([\d.]+)',(R/'main/work/kv/verify4.log').read_text())
shared=sum(math.prod(T[f'blk.0.ffn_{x}_shexp.weight'][0])//256*176 for x in ('gate','up','down'))/3
reads=max((shared+4*6912000/3+6912000/9*c)/s/1e3 for c,s in zip((7,4,7),(862,863,862)))
# Whole tokens of the real model (main/work/t41/full.log): the two texts the placement was made from need almost no copies,
# so their time less the memory reads is the cost of launches, host work and exchange. The other two texts test it.
# Only positions from 1000 on: window and selection of the attention are full there, so this is the cost in a real chat.
log=(R/'main/work/t41/full.log').read_text()
ms=lambda ph,w=0: [float(t)-w*float(ns)/1e3 for p,t,ns in re.findall(rf'MEASURED T1 phase={ph} pos=(\d+) forward_us=([\d.]+).*wait_ns=(\d+)',log) if int(p)>=1000]
fitted=ms('fit-code',1)+ms('fit-prose',1); assert len(fitted)==2000
speed=(862e3,863e3,862e3); step_reads=max(dense)/862e3+sum(per)*2/862e3
step_overhead=round((sum(fitted)/len(fitted)-step_reads)/40,1)
held={ph:round(sum(ms(ph))/len(ms(ph)),1) for ph in ('test-code','test-prose')}
print('whole step us',sum(fitted)/len(fitted),'reads',step_reads,'overhead per layer',step_overhead,'held out',held)
ram=dict(schema_version=1,spec_id=N,spec_type='ram_tier',hw_id='3x_mi50_gfx906',world=3,blocks=9,layers=40,experts=384,used_per_token=6,expert_bytes_by_layer=per,
  resident_cut=[3,3,3],cold_cuts=[[4,2,3],[3,2,4]],h2d_gbs=[14.06,7.16,14.07],hbm_alone_gbs=[862,863,862],hbm_during_copies_gbs=[787,811,788],
  fetch=dict(fixed_us=fit['fixed_us'],per_expert_us=fit['per_expert_us'],max_error=.02,validation={k:fit[k] for k in ('fit','held_out','by_experts','worst_layer_error','single_fetch_median_error','single_fetch_p90_error')},
             limits='fetch path alone on idle kernels; mean over many fetches, one fetch can be 9 percent off (p90)',data_sha256=hashlib.sha256((R/'main/work/iron/calib.csv').read_bytes()).hexdigest()),
  memory=dict(card_limit_bytes=min(rows[r]['cap'] for r in rows),dense_bytes=dense,context_bytes=ctx,slot_bytes=slots,work_bytes=[rows[r]['external'] for r in range(3)],ram_limit_bytes=31<<30),
  context_tokens=1048576,cache=dict(ordinary_slots=36,slot_bytes=[x//36 for x in slots],planes=[[1048576//q_,st,q_] for q_ in (2,2,2,1) for st in (288,68)],policy='per card, oldest use out first; lent slots end when the context reaches them (ram_cache.hpp, ram_kv_tail.hpp, ram_engine.hpp)'),
  defaults=dict(cards_experts_per_layer=275,miss_rate=0.0244,rows=1,overlap=True,layer_overhead_us=step_overhead,dense_bytes=dense,extra_bytes=[0,0,0],fetch_fixed_us=fit['fixed_us']),
  measured_parts=dict(ffn_layer_fp32_us=float(m[1]),ffn_layer_q8_us=float(q[1]),memory_reads_in_it_us=round(reads,1),overhead_q8_us=round(float(q[1])-reads,1),scope='FFN only, smallest expert type',whole_step_us=dict(few_copies=round(sum(fitted)/len(fitted),1),**held),whole_step_scope='FP32, one token at a time, positions from 1000 on, 1M context reserved; few_copies is without the wait for RAM'),
  not_modelled=['index selection beyond 512 rows: 22 to 26 ms per site measured at 1M rows (8 sites)','index selection growth beyond 2000 tokens','reuse of experts copied for earlier tokens: ram-replay calculates it from recorded routes, then give its miss_rate here'],
  sources=dict(h2d='main/work/bw/bw.log MEASURED',hbm='COMMON.md UPDATE 10 MEASURED',memory='main/work/start/start.log MEASURED real load',ram_limit='main/work/b6/big.log: largest immovable store tested, 31 GiB',fetch='main/work/iron/calib.csv, fit.py MEASURED',overhead='main/work/t41/full.log MEASURED whole tokens minus DERIVED reads',miss_rate='main/work/t26/split26 DERIVED by ram-replay at full context, mean of two held-out texts'))
for role,o in (('models',model),('plans',plan),('ram',ram)):
    p=E/'specs'/role/(N+'.json'); p.parent.mkdir(exist_ok=True); p.write_text(json.dumps(o,indent=2,sort_keys=True)+'\n')
