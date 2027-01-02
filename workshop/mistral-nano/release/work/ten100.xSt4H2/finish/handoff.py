from pathlib import Path
import subprocess, os, re, statistics, json
from collections import Counter
base=Path('../../..').resolve()
repo=base/'release/src'
tool=repo/'tools/m5n'
h=(Path('finish/promoted.hash')).read_text().strip()
assert h==subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()
ev='ten100.xSt4H2/'
log=Path('finalcheck.log').read_text()
assert 'FINISH paused 0.0' in log and '3391 blocks, 0 errors' in log
assert Path('tagA.tracehash').read_bytes()==Path('finalcheck.tracehash').read_bytes()
assert Path('finalcheck.kl').read_text().count('top1=638/640 mean_KL=0.000800194202')==3
s=Path('finish/summary.txt').read_text().splitlines()
assert all(f'recall {i} 10 10 10' in s for i in [0,1])
results=json.load(open('finish/measured.json'))
data={}
for r in results:
 if r['depth']:
    data.setdefault((r['active'],r['count'],r['exchange']),[]).append(r['summary'])
assert len(results)==18 and len(data)==8
for j in [6,8,10,12]:
 a,b=sorted(results[j:j+2],key=lambda r:r['exchange'])
 assert all(b['summary'][i]>a['summary'][i] for i in [0,1,2])
for t in [0,1]:
 assert sorted(x[6] for x in data[10,256,t]) == [2554,2560,2560,2560]
ids={}
for line in log.splitlines():
 if line.startswith('ROUND '): round_id=int(line.split()[1])
 if line.startswith('row probe '):break
 if line.startswith('VJ_M5N_RESULT '):
    x=json.loads(line.split(' ',1)[1]);ids.setdefault(round_id,{})[x['id']]=x['ids']
assert ids[10]==ids[12] and all(ids[j]==ids[0] for j in [1,6,7,8,9,11,13])
def triple(n,L,flag):
 return ' / '.join(f'{statistics.median(c):.3f}'for c in list(zip(*data[n,L,flag]))[:3])
scores=[]
for n,L in [(10,256),(10,64),(8,256),(8,64)]:
 scores.append(f'| {n} | {L} | {len(data[n,L,1])} | {triple(n,L,0)} | **{triple(n,L,1)}** |')
order=['dense','routing','up','down+mix','AR+lat','index','attention','GDP','rest','sum']
labels=['Dense','Routing + stage 1','Expert up + stage 2','Expert down + mix','Exchange + latent','Sparse index','Attention','GDP','Other','Profiled total']
times={}
for l in s:
 if not l.startswith('profile '):continue
 _,flag,m,r,*b=l.split()
 times[int(flag),int(m),int(r)]={k:float(v)for k,v in (f.split('=') for f in b[:-2])}
 times[int(flag),int(m),int(r)]['sum']=float(b[-1])
def ranks(m,key,flag=1):return ' / '.join(f'{times[flag,m,r][key]:.3f}' for r in range(3))
buckets=[f'| {label} | {ranks(20,field)} | {ranks(30,field)} |' for field,label in zip(order,labels)]
section=f'''## Promoted build, 2026-12-28

Code commit `{h}` on `m5n/release`. The zero-flag launcher uses `release/work/n32bank`. Its Q8 readers share the in-place N32 weight layout across prefill and decode. The BF16 router keeps its precision. Use the matched host and code objects from this build together. `SHA256SUMS` covers the host and all 110 deployed code objects. The previous `regbank` build remains available separately.

**Keep the smaller FP16 exchange.** Four alternating pairs at ten active sessions and 256 output tokens improved on median, slowest and visible rates in every pair. The median gain was 2.12% and the slowest-chat gain was 2.65%. The new wide standalone exchange sends 6,144 payload bytes and one 32-bit release flag per row per peer. It retains FP16 operands, rank order, alternating banks, timeouts and the closing system fence. Fused expert down and latent transfers retain their existing formats.

### One-load full-model comparison

Values are **median / slowest / median visible** in tokens/s per chat, then the median of each statistic over repeats. Decode excludes the first prediction. Visible rate counts prose after `[/THINK]` over the entire decode interval, excluding EOS. All 64-token samples were still thinking. At 256 tokens the ten chats averaged 42.8 visible tokens and at least one had zero. The sustained target of 100 tokens/s per chat remains open.

| Active | Output tokens | Runs per version | Previous exchange | Promoted exchange |
|---:|---:|---:|---:|---:|
{chr(10).join(scores)}

One 249,984-token fixture was copied into ten separate GPU slots with different questions, giving 250,006–250,008 prompt tokens. This measures a full engine with independent scans and divergent tails. It uses one source document. The Pi client, cold prefill and cached Turn 2 were outside this check. Earlier Pi results below belong to older builds.

* The 256-token order was ABBA BAAB with A as the previous exchange. The promoted aggregate was 783.134 decode tokens/s. Raw decoding matched 2,560/2,560 IDs across the two versions. Both gated versions reproduced 640/640 short tokens on ten lanes and 512/512 on eight. At 256 tokens each version matched raw on three of four ten-lane repeats. Each produced the same alternate sequence once, on worker 9 at zero-based positions 249–253 and 255. The two sets of four output traces were identical. Individual repetitions are not deterministic.
* Full-vocabulary teacher-forced traces matched the previous exchange byte for byte at M10, M20 and M30. Each achieved 638/640 top-one agreement and mean KL 0.000800194202 against the original reference. Both exchanges retrieved all three needles on each of ten copies. These checks cover this fixture only.
* GPUQ job `75ec231a04e94cff91299637d6d72db4` ran at 175 W and 1140 MHz. Peak GiB by rank was 28.351 / 28.316 / 27.796. Peak junction/HBM was 83/67, 79/64 and 81/69 °C. Zero pause time, zero UE/DE and zero queue release errors.

### Remaining verifier costs

Milliseconds per step in rank 0 / 1 / 2 order. The 12-step device profile charges overlapping stages to the last finishing kernel. Totals include measured gaps and rounding. Each column covers the target verifier alone. Drafting, scheduler time and client latency are outside these buckets.

| Stage | M20 | M30 |
|---|---:|---:|
{chr(10).join(buckets)}

The previous exchange plus latent stage took {ranks(20,'AR+lat',0)} ms at M20 and {ranks(30,'AR+lat',0)} ms at M30. Separate uninstrumented 32-step verifier timings fell from 19.23935 to 18.64167 ms at M20 and from 27.00723 to 25.62291 ms at M30. All fixed-width checks had zero token differences. Dense and expert down remain the largest individual buckets at M30.

### Closed experiments and evidence

* Paired K blocks, deeper register slabs, activation LDS staging, fused four-way reduction and two-workgroup variants failed to give a repeatable model-level win. The isolated bias-corrected four-bit dot improvement reversed in the full model. Keep the existing expert codebook.
* Earlier fused peer push lost on narrower batches. Owner-side rounded sums exceeded the capture error limit. Skipping the exchange changed 626/640 and 933/960 predictions at M20 and M30. Those bypass timings are diagnostic only.
* Forced depth two and depth three lost to gated drafting. W4 dense projections and expert pruning remain disabled. The speed and Q8 bandwidth conditions for testing W4 were not met.
* A previous Card 0 microbenchmark fault came from an S16 test using eight-part scratch. The corrected harness allocates sixteen parts and validates shape bindings. It passed 1,440 CPU bounds checks and 216/216 hardware cases. Never reuse the old harness.
* Evidence under `release/work/{ev}` includes `finalcheck.log`, `finalcheck.jsonl`, `finalcheck.kl`, `tagA.tracehash`, `finalcheck.tracehash`, `finish/summary.txt` and `finish/paired-diff.txt`. The CPU audit, cache tests, kernel comparisons, bounds checks and repaired screen are in `wave4/audit/deploy.log`, `rcpu.log`, `checkbank.log`, `finish/rebuild.log`, `capcheck.log` and `axC.log`. Production excludes the benchmark driver and timestamp module.
'''
hand=tool/'HANDOFF.md'
old=hand.read_text()
assert '## Promoted build' not in old
old=old.replace('The launcher uses confidence-gated depth one. The 30-row ABI supports depth two on ten lanes.', 'The launcher uses confidence-gated MTP up to depth two with 30 target rows. At nine or ten active lanes the second draft requires predicted reach above 0.80. Smaller batches use the measured cost gate. Only the draft block uses a 128-token window in a 2,048-position ring. Target attention retains the full context. Persisted checkpoints bind to the model, build, ring and window settings.')
old=old.replace('The current binary and code objects are under release/work/regbank. The previous binary remains in release/work/banked.', 'The current binary and code objects are under release/work/n32bank. The preceding depth-one profile remains in release/work/regbank.')
assert old.count('## Defaults')==1
hand.write_text(old.replace('## Defaults',section+'\n## Defaults',1))
outer=base/'HANDOFF.md'
banner=outer.read_text()
marker='# 2026-12-28 update for Pi swarms'
assert banner.count(marker)==1 and banner.startswith('# Primary Pi profile, 2026-12-28')
outer.write_text('''# Primary Pi profile, 2026-12-28

Run `nano-swarm` to serve ten private 250,880-position K8V4 slots at 127.0.0.1:8137 and `./pi-swarm` for the coordinator. The current [production handoff](release/src/tools/m5n/HANDOFF.md) and [experiment log](release/src/tools/m5n/LEARNED.tsv) cover the released code, measurements and closed experiments. Session storage remains in `release/work/production`. Default MTP depth is confidence-gated up to two, with 32-row interleaved reads. Keep the workstation GPUQ and thermal rules in force.

'''+section+'\n'+banner[banner.index(marker):])
tsv=tool/'LEARNED.tsv'
rows=[]
def row(lever,result,evidence,measurement):
 cols=['2026-12-28',h,lever,result,ev+evidence,measurement]
 assert all('\n' not in c and '\t' not in c for c in cols)
 rows.append('\t'.join(cols))
row('In-place N32 Q8 and bounded draft ring','KEEP','finish/rebuild.log + rcpu.log + checkbank.log + wave4/audit/deploy.log','Matched packed prefill and decode readers. Gated K<=2, second reach >0.80 at 9–10 lanes. Draft window 128 in a 2048-position ring. Full target history. Build binds snapshots. Audit 0 P0 and 0 P1.')
for n in [10,8]:
 row(f'{n} active at 250K, gated K<=2','KEEP','finalcheck.log + finish/summary.txt', 'Median / slowest / visible median decode tok/s/chat. Previous to promoted exchange. '+' '.join(f'{length} tokens ({len(data[n,length,1])} runs each) {triple(n,length,0)} to {triple(n,length,1)}.'for length in [64,256])+' Separate GPU copies of one prefix, divergent questions. Engine only. No visible text at 64 tokens.')
row('Row-level FP16 exchange','KEEP','finalcheck.log + finalcheck.jsonl + finish/row.gate','Improved all four 256-token pairs at 10 active. 783.134 aggregate tok/s. 6144 B + one flag per row. 47 VGPR, 5792 B text, 0 spills, 0 MUL32. 175 W 1140 MHz. Peaks 28.351 GiB, 83/69 C. Zero pauses, UE and DE.')
row('Full model exchange parity','PASS','finalcheck.kl + tagA.tracehash + finalcheck.tracehash + finish/paired-diff.txt','Full M10/20/30 traces byte-identical across exchanges. Each 638/640 top-1 and mean KL 0.000800194202 vs original. Recall 3/3 on all 10 slots both arms. Raw 2560/2560. Each K2 arm had 3/4 exact 256-token runs and the same 2554/2560 alternate once on worker 9. Short 640/640 and 512/512.')
for m,prior,now in [(20,'19.23935','18.64167'),(30,'27.00723','25.62291')]:
 row(f'M{m} verifier buckets','MEASURE','finalcheck.log + finish/summary.txt',f'32-step wall {prior} to {now} ms. 12-step device profile ms/step by rank 0/1/2, excludes drafts. '+', '.join(k+' '+ranks(m,k).replace(' ','') for k in order)+'.')
row('Paired K, deeper slabs, LDS and reduction variants','DROP','pairA.log + slabX.log + slA.log + foA.log + duoA.log','No repeatable benefit from paired K, R7/R8, activation staging, fused four-way reduction or two-workgroup schedule.')
row('Earlier peer push, rounded sums and bypass','DROP','x3A.log + runS.log + starbound.py + tagA.log','Earlier push lost on smaller widths. Owner rounding exceeded 1e-4. Exchange bypass changed 626/640 at M20 and 933/960 at M30.')
row('Bias-corrected expert dot and forced depths','DROP','biasA.log + tagA.log','Isolated expert win reversed in the full model. Forced K2 and K3 lost. W4 dense and expert pruning remain off. No proof of the Q8 bandwidth floor or qualifying sustained speed.')
row('S16 microbenchmark scratch overrun','FIXED','axB.log + capcheck.log + axC.log','Isolated Card 0 harness fault. Replaced eight-part scratch with sixteen and checked configuration bindings. 1440 offline bounds checks and 216/216 hardware cases passed after repair.')
with tsv.open('a') as f:f.write('\n'.join(rows)+'\n')
print('updated',hand,outer,tsv,len(rows))
