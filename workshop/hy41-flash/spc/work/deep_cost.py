#!/usr/bin/env python3
"""Read-only arithmetic for DEEP-READING.md, ms per batch unless noted."""
from pathlib import Path
import collections, csv, re, statistics, gzip
R=Path(__file__).resolve().parents[2]; M=R/'mri/1227'; D=R/'spd/work/cards'
log=(D/'cert-bab54646-deep.log').read_text(errors='replace'); old=gzip.open(M/'raw-log.gz','rt',errors='replace').read()
def windows(text,total,lo,hi):
 a=[(int(n),float(t),int(m),int(j))for n,t,m,j in re.findall(r'reading (\d+) of '+str(total)+r', ([.\d]+) s, heat \[(\d+), (\d+)\]',text) if lo<=int(n)<=hi]
 if len(a)<2:return
 u,t,_,_=a[0];v,w,_,_=a[-1];print(f'{total=} {u}..{v} in {w-t:.1f}s {(v-u)/(w-t):.3f} t/s {128000*(w-t)/(v-u):.2f}ms/128 jmax={max(q[3] for q in a)} mmax={max(q[2] for q in a)}')
for m in re.finditer(r'(\d+) tokens, way 31, (\d+) batches: switch ([.\d]+) ms, reading ([.\d]+) ms \(waited for rows ([.\d]+)\), switch back ([.\d]+) ms',log):
 n,b,a,r,w,z=map(float,m.groups());print('cert',m.groups(),f'{1000*n/r:.2f} t/s {r/b:.2f} ms/batch')
print(re.findall(r'"prompt_tokens": (\d+), "completion_tokens": \d+, "reused_tokens": 0, "prompt_ms": (\d+)',log))
for n in (62565,196012,980144):windows(log,n,n-20000,n)
for i in [64000,200000,500000,980144]:windows(log,980144,i-20000,i)
for i in [64000,200000,980144]:windows(old,980144,i-10000,i)
print('latest',re.findall(r'reading \d+ of 980144, [^\n]+',log)[-1:]);print('PREINTERVAL',log.count('PREINTERVAL'))
parts={
 'experts':'expert_up expert_down', 'route+misc':'top_16 shared_act plan gather expert_act combine',
 'attn GEMM':'qa+gate+kv_a q_b k_b values out kv_a',
 'ffn GEMM':'router rd+sh_gu shared_down routed_up dense_gate+up dense_down engram_kv',
 'window':'attend latents', 'relay':'exchange_attn exchange_ffn exchange_lists',
 'index prep':'index_k index_store index_q far_query far_keys far_pack',
 'score':'far_score','pick':'far_pick','rerank+merge':'far_exact far_merge', 'packed attn':'far_attend'}
label={p:k for k,v in parts.items() for p in v.split()}; vals=collections.defaultdict(collections.Counter); kernel=collections.defaultdict(collections.Counter); calls=collections.Counter(); waves=collections.Counter()
for row in csv.DictReader(open(M/'reading_launches.csv')):
 b=int(row['batch']);p=row['part'];d=float(row['us_with_stamp'])/1000
 if row['card']!='0':continue
 calls[b]+=1; vals[b][label.get(p,'others')]+=d; kernel[b][p]+=d;waves[p]+=int(row['waves'])
print('other',set(kernel[15000])-label.keys());print('card0 ms stamped'); keys=[*parts,'others'];bs=[900,3000,15000]
for k in keys:print(f'{k:20}',*[round(vals[b][k],3) for b in bs]);
for b in bs:print('stamp sum',b,calls[b],round(sum(vals[b].values()),4),{x:round(kernel[b][x],3) for x in ('expert_up','expert_down','far_query','far_score','far_attend','exchange_lists','site_ffn')})
print('64,128 suffixes, normalized /128 (last 64 counts as half).')
knots=[]
for app in ['A','M3']:
 for first,n,nb,read in re.findall(r'PROMPT case sw-at-(\d+): (\d+) tokens, way \d+, (\d+) batches: .*?reading ([.\d]+) ms',(D/f'{app}-deep.log').read_text()):
  real=int(n)-int(first); eff=(real+63)//64/2;print(app,n,real,eff,round(float(read)/eff,2),round(real*1000/float(read),2))
  if app=='M3':knots.append((int(n),float(read)/eff))
knots.sort();knots.insert(0,(0,knots[0][1]))
for n,read in re.findall(r'(\d+) tokens, way 31, \d+ batches: switch [\d.]+ ms, reading ([\d.]+) ms',log):
 n=int(n);read=float(read)/1e3; a=0
 for (x,y),(t,z) in zip(knots,knots[1:]):
  if n<=x:break
  d=min(n,t)-x;a+=d*(y+d*(z-y)/(t-x)*.5)
 active=a/128000
 print('linear proxy',n,'reader s',read,'work s',round(active,2),'residual s',round(read-active,2),'fraction active',round(active/read,4),'bracket',round(read-active*1.1,2),round(read-active*.9,2))
# Useful operation floors: card 0, non-final. 3840 * 1725 MHz. No credit for skipped work except final layer omission.
nh=30*22+11*11;v=nh*256;mac=3840*1725
jobs={'experts':40*16*3*1536*512,'attn GEMM':3072*(41*1024+42*576+v)+v*1024+nh*512*(192+256)+v*3072,'ffn GEMM':40*3072*(512+1536+2*512+512+1536)+3*4608*3072+4*1536*15360,'window':30*22*512*1088,'index prep':12*128*3072+11*2048*1024+11*16*3072,'packed attn':11*11*2048*1088,'rerank':11*511*16*128}
print('MAC count',jobs,round(sum(jobs.values())/1e9,4),'GMAC/token');costs={k:v/mac for k,v in jobs.items()};print('useful FP32 us',costs,'sum',sum(costs.values()))
for pos in (65536,200000,980144):
 scan=pos/12*2048*11;sc=scan/(4*mac); link=93*2*((3072*128*2+59)//60)*64/6850/128;pick=pos/12*11*4/842000;print(pos,'scan,pick1,pick5,link',sc,pick,5*pick,link,'floor',sum(costs.values())+sc+link+pick,'ideal t/s',1e6/(sum(costs.values())+sc+link+pick))
print('diagnostic 128 projection, apply trace128a.sheet 1536..1919 ratios only to comparable blocks; no normalization')
r={'experts':(435.5+229)/(493.7+252.8),'attn GEMM':(177.5+136.2+44.1+46.1+56.5)/(195.7+153.8+53.3+62.8+65.3),'ffn GEMM':(128.8+36.6+52.4+20.9+5.6+3.1)/(139.3+41.2+62.1+22.1+6.4+3.5),'relay':178.4/188.5}
print(r)
for k in keys:print(f'{k:20}',*[round(2*vals[b][k]*r.get(k,1),2)for b in bs])
for b in bs:print(b,'projected',round(sum(2*vals[b][k]*r.get(k,1) for k in keys),2))
