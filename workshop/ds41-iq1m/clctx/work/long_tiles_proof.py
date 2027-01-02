import json,os,subprocess,sys
R='/srv/dev/projects/ds41-iq1m'; IR=R+'/gate/math_engine/iron-rule'; d=R+'/clctx/work/tile/proofs/iq-tile-long'; os.makedirs(d,exist_ok=True)
S='main/work/cards/tile20a.log'; six=6*32300.0 # us per six words, 64-row path
ref=('Any one of: (1) n20k, float: keys, KV or windows of layers 0-19 outside the limits of tools/iq_tile_state_cmp.hpp, or a needle missed; (2) 64K: the last 1,280 words through a tile differ from the 64-row path from the same state by more '
 'than these limits, or an older row changed; (3) one of the 8 needles at 64K missed; (4) the tiles of the 64K text take more than 106 s (120 percent of the slow end of 75 to 88 s), or a tile between 33,280 and 64,000 words more than 2,200 ms; '
 '(5) the whole 64K text with rests and rows from disk takes more than 700 s, a third of the 64-row path.')
def run(o,save=True):
    p=dict(id='iq-tile-long',before=dict(rows=6,layer_overhead_us=o),after=dict(rows=6,layer_overhead_us=0.0),evidence=dict(rows=dict(label='DERIVED',source='long prompt as units of six words'),layer_overhead_us=dict(label='DERIVED',source='before: fitted to 193,800 us per six words, MEASURED long20e; after: the smallest value the rule knows. It has no tiles of 1,280 words, so its forecast is slower than the calculated one')),refuted_if=ref)
    json.dump(p,open(d+'/p.json','w'),indent=1); return json.loads(subprocess.run([IR,'ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json'],cwd=d,capture_output=True,text=True).stdout)
r=run(4000.0); r=run(round(4000+(six-r['before']['step_us'])/40,3)); print('rule: ok',r['ok'],'per word',r['baseline_us'],'->',r['forecast_us'],r.get('reasons'))
M=lambda n,v,s:dict(name=n,label='MEASURED',value=v,source=s); D=lambda n,v,s:dict(name=n,label='DERIVED',value=v,source=s); save=six-6*r['forecast_us']
q=dict(claim='Prompts of 16,384 to 1,048,000 words are read by the prompt tile (layers 0-19 for every word, layers 20-39 for the last 384) instead of the 64-row path. Judged at 65,536 words, float (set fa). Unit: us per six words of the prompt.',
 baseline_us=r['baseline_us'],forecast_us=r['forecast_us'],inputs=[
 M('64-row path, words 16,512 to 20,480: ms per word while active, single disk reads of Engram rows in it; without them',[32.3,23.6],'main/work/cards/long20e.log: active 128.2 s and 34.5 s of rows for 3,968 words'),
 M('14 tiles of 1,280 words up to word 17,920: least, mean, most ms',[1448,1454,1463],S),M('growth per 1,000 words of position, ms',0.32,S),
 dict(name='scan and choice of layers 2, 8, 14, us per row at 16,384 keys (SIMULATED; taken in full only for the slow end)',label='ESTIMATE',value=[49.3,128.6],source='clctx/work/far_sim_sel.log'),
 dict(name='choice of layer 20 and of one layer of 24-36, us per row at 65,536 keys (SIMULATED), one launch per row, last tile only',label='ESTIMATE',value=[1417,773],source='clctx/work/far_sim64.log'),
 M('Engram rows from cold disk, ms per word: one after the other; 96 words under way, equal byte for byte',[8.0,0.89],S+' and clctx/work/engram_rows.log'),
 D('one tile, ms, fast and slow end: to 17,920; 33,280; 49,920; 65,152 (1,152 words); last 384 words',[[1457,1577],[1462,1689],[1467,1810],[1325,1729],[848,1768]],'clctx/work/tile_forecast.py'),
 D('64K text, s: 52 tiles; rests with the rows from disk in them; all; 64-row path without rests',[[75,88],[68,208],[143,296],2117],'clctx/work/tile_forecast.py; rest of 1.3 to 4 s per tile is an assumption, tile20a rested 8 to 13 s because of the single reads')],
 iron_rule=[['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']],
 impact=dict(path='prompt',rows=6,parts=[dict(op='prompt_path_64_rows',block=['64-row prompt path'],layers=40,delta_us=round(save/40,3),mechanism='other')],step_us_saved=round(save,1)),
 cpu_check=dict(log='clctx/work/bounds_tight_long8.log'),screen=dict(none='The tile splits its rows over three cards and exchanges every layer; one card alone cannot read a prompt.'),
 active='MEASURED LONG tile fa-0 to',refuted_if=ref)
json.dump(q,open(d+'/proof.json','w'),indent=1)
sys.path[:0]=[R+'/gate',R+'/gate/math_engine']; import merge_gate as g; from engine import lessons
q['_dir']=d; e=g.check(q,True); print('gate:',e or 'PASS')
try: print('credit:',lessons.credit(q,slug='iq-tile-long'))
except Exception as x: print('credit:',type(x).__name__,x)
