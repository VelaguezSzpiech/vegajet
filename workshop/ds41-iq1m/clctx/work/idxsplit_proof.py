# writes proofs/idxsplit/{p,proof}.json and brings proofs/l20split up to what was built
import json, subprocess
IR='/srv/dev/projects/ds41-iq1m/gate/math_engine/iron-rule'; B=11862016
def rule(d):
    r=json.loads(subprocess.run([IR,'ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json'],cwd=d,capture_output=True,text=True).stdout); assert r['ok'],r; return r['baseline_us'],r['forecast_us']
M=lambda n,v,s:dict(name=n,label='MEASURED',value=v,source=s)
D=lambda n,v,s:dict(name=n,label='DERIVED',value=v,source=s)
keys=D('Keys on cards 1 and 2: they already hold all index keys of layers 2, 8, 14 and 20 (four planes per card, loaded and written today, also with the switch off). Bytes written per new word and card: 34 for each of layers 2, 8, 14 (one key of 68 B per two words), 68 for layer 20; 170 per card and word, 340 for both, about 0.03 us at 12 GB/s. The split adds none of this, so nothing is taken off the saving',[34,68,170,340],'core/ds41_iq1m_index.hpp peers, publish_emitted_kv_and_ikey in core/ds41_iq1m_prefill_flow_m6.hpp')
mem=D('memory per card, bytes: scores 8,404,992, radix work, queries, lists, packs. Allocated only if an arm has the switch, counted against the card limit before the weights are loaded: the run is refused instead of an expert being moved',B,'core/ds41_iq1m_index_split.hpp kBytes; --dry prints it')
thr=D('threshold: rows x keys at least 393,216 and 98,304 keys. Below it the old launches run unchanged: one row at 262,128 stays as it is in all four layers',[393216,98304],'0.71 ns per row and key with six rows, 0.89 with one (2,245 us / 3,144,000; 468 us / 524,000); two thirds of 393,216 are 187 to 234 us against a hand-over of 70 to 130 us')
tr='clctx/work/traces/far4.p1047920.tsv, arm 1, packet times'; t2='clctx/work/traces/far3.p262128.tsv, arm 1, packet times'
d='proofs/idxsplit'; p=json.load(open(d+'/p.json')); p['after']['extra_bytes']=[B]*3; p['evidence']['extra_bytes']={'label':'DERIVED','source':'kBytes in core/ds41_iq1m_index_split.hpp, one buffer per card, printed by --dry'}; json.dump(p,open(d+'/p.json','w'),indent=1); b,f=rule(d)
json.dump({
 'claim':'LONG CONTEXT ONLY, judged at position 1,048,000: layers 2, 8 and 14 work like layer 20 in proof l20split: every card scores its third of the keys for all six rows in one pass, picks its own best 512 rows with the batched radix kernels and writes ids and scores to card 0, which merges them. Today card 0 does all of it alone while cards 1 and 2 wait: three passes of two rows, because the score area holds no more, then one radix after the other. Same scores, same selection. Switch idxsplitlow (bit 57), beside idxsplit20 (bit 56).',
 'baseline_us':b,'forecast_us':f,
 'inputs':[
  M('one of layers 2, 8, 14 now, six rows at 1,047,920, us: scan, radix',[1600,644],tr),
  M('one of layers 2, 8, 14 now, one row at 1,047,920, us: scan, radix; forecast after 279 (DERIVED), 0.57 ms per step for the three',[355,113],tr),
  M('one of layers 2, 8, 14 now, six rows at 262,128, us: scan, radix; forecast after about 380 (DERIVED), 1.4 ms per step for the three',[395,456],t2),
  M('wave_score_mx4_m6, six rows, 131,072 keys, us; scaled to 174,816 keys: 527',395,t2),
  M('batched radix without block plane, six rows, 262,144 keys, us; a third of 524,000 keys is less',[201,218],'attn/work/cardlaunch_v9*.log'),
  D('hand-over, six rows, us: queries to the host and back 25, flags 26, pack 5, merge 17 (simulated), rounded up',100,'far4 copy and flag times; clctx/work/cut_sim.log'),
  thr,keys,mem],
 'iron_rule':[['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']],
 'impact':{'rows':6,'position':1048000,'parts':[
  {'op':'index_scan','block':['wave_score'],'layers':3,'delta_us':1070.0,'mechanism':'less_work','now_us':1600.0,'change':{'launches':2,'bytes':95018644,'weights':0},
   'simulated':{'base':{'log':'clctx/work/sim/lowbase.json','kernels':{'vj_ds41_iq1m_wave_score_mx4_m6@2047':3}},'new':{'log':'clctx/work/sim/lownew.json','kernels':{'vj_ds41_iq1m_wave_score_mx4_m6@683':1}}}},
  {'op':'index_radix','block':['hist','digit','count','emit'],'layers':3,'delta_us':344.0,'mechanism':['less_work','fewer_launches'],'now_us':644.0,'change':{'launches':45,'bytes':50304000,'weights':0}}],
  'step_us_saved':4242.0},
 'cpu_check':{'log':'clctx/work/idxsplit_cpu.log'},
 'screen':{'none':'The saving is the split over three cards and the hand-over between them; one card alone cannot show it. Its kernels were timed alone before.'},
 'active':'INDEX_SPLIT ran layers=2,8,14 rows=6 .*switch=idxsplitlow',
 'refuted_if':p['refuted_if']},open(d+'/proof.json','w'),indent=1)
d='proofs/l20split'; p=json.load(open(d+'/p.json')); p['after']['extra_bytes']=[B]*3; p['evidence']['extra_bytes']={'label':'DERIVED','source':'kBytes in core/ds41_iq1m_index_split.hpp, one buffer per card, printed by --dry'}; json.dump(p,open(d+'/p.json','w'),indent=1); b,f=rule(d)
q=json.load(open(d+'/proof.json')); q['baseline_us'],q['forecast_us']=b,f
q['inputs']=[i for i in q['inputs'] if not i['name'].startswith(('layer 20 now, six rows at 262','threshold','Keys on cards','memory per card'))]+[
  M('layer 20 now, six rows at 262,128, us: scan, radix; forecast after 670 to 730 (DERIVED), about 0.7 ms less. One row there is below the threshold',[787,587],t2),thr,keys,mem]
q['cpu_check']['log']='clctx/work/idxsplit_cpu.log'
json.dump(q,open(d+'/proof.json','w'),indent=1)
