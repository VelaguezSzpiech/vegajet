# proofh.py   writes proofs/split-prefill-heads64/{p.json,proof.json} from replayh.log
import json,re; H='/srv/dev/projects/hy41-flash/split/work/prefill128/'; D='/srv/dev-bulk/builds/hy41/split9/wk/proofs/split-prefill-heads64/'
T={m[1].strip():(float(m[2])+float(m[3]))/2 for m in re.finditer(r'^(\S.{27}) forwards +([\d.]+) +[\d.]+  backwards +([\d.]+) +[\d.]+  relL2',open(H+'replayh.log').read(),re.M)}
ch=lambda s: len({(i*s//256)%16 for i in range(64)})
# name: card today us, launches, rows in all, cols, stride, pieces today, form expected
M={'q_b window':(152.0,30,5632,1024,1088,256,256),'q_b sparse':(137.5,11,2816,1024,1088,128,128),'k_b window':(96.6,30,512*22,192,204,64,128),'k_b sparse':(62.5,11,512*11,192,204,64,128),'v_b window':(131.5,30,256*22,512,544,128,128),'v_b sparse':(151.6,11,256*11,512,544,64,64),'routed_up':(134.6,40,3072,1536,1632,256,128)}
base=ratio=form=0; N=64; ops={}
for n,(card,L,rows,cols,st,c0,c1) in M.items():
    a,b=T[f'{n} today {c0}'],T[f'{n} new {c1}']; f=lambda s,c,old: s+4.18*rows*N*(cols/c if cols%c==0 else cols//c+1)*4/1e6*(16/ch(int(cols/c+.99)*128) if old else 1)+.24*rows*2*st/1e6*(16/ch(st)-1)+20
    fa,fb=f(a,c0,1),f(b,c1,0); print(f'{n:11} card today {card:6.1f} | simulator {a:6.1f} -> {b:6.1f} | formula {fa:6.1f} -> {fb:6.1f}'); base+=card*L/N; ratio+=card*(1-b/a)*L/N; form+=(fa-fb)*L/N
    
    if 'sparse' not in n: ops[n.split()[0]]=(card,card*b/a)
print(f'us a token: today {base:.0f}, saving by ratio {ratio:.0f}, by formula {form:.0f}'); step=round(ratio*N)
src='prefill/work/cards/v6-64-c0.log and v7-64-c0.log, 64 rows, card 0, us a launch: q_b 152.0 window / 137.5 sparse, k_b 96.6 / 62.5, v_b 131.5 / 151.6, routed_up 134.6'
p=dict(claim=f'At 64 rows q_b, k_b, v_b and routed_up cost {base:.0f} us a token on card 0 in today\'s form; in vj_hy41_pre_diag they cost about {ratio:.0f} less.',mechanism='kernel',baseline_us=round(base*N),forecast_us=round(base*N)-step,
 baseline_note='DERIVED for 64 prompt tokens: us a launch times launches a batch (30 window, 11 sparse, 40 routed up, the smaller counts of lists.log).',
 inputs=[dict(label='MEASURED',source=src,value=152.0),dict(label='DERIVED',source=f'card time times new / old of the simulator d6476e8ccf61 (split/work/prefill128/replayh.log): {ratio:.1f} us a token less; the simulator\'s own times give 39.3',value=round(ratio,1)),
  dict(label='DERIVED',source='split/work/prefill128/chan.py, correction fitted on diag1, unreliable: it missed the latents. us a token less',value=round(form,1)),
  dict(label='DERIVED',source='split/work/prefill128/lists.log: rows, columns, matrices, strides and pieces of the four launches read from the engine\'s launch lists at positions 0, 64, 128, 192, 256, 320 and 1920: the same everywhere',value=7)],
 impact=dict(rows=64,step='64 prompt tokens',parts=[dict(op='rest',layers=1,delta_us=step)],step_us_saved=step),
 decisions={'fixed':'by the coordinator before the run; the program prints them. Medians each way.','1':'Allowed: at least 10 % faster in both directions; error of every matrix at most 1.5 times today\'s and at most 4.1e-7, or exactly today\'s bits; of those the fastest by the mean of both directions.','2':'The block is built in from 60 us a token on, summed over the matrices with the real launches a batch. Under that: OUT.'},
 checks=dict(correct='every result of every timed launch: relL2 against double once, then the same bits',buffers='y and scratch full of NaN before every timed launch, rows behind a matrix must stay NaN, gaps between buffers, counters back at zero',addresses='every launch proven from its own record; ten wrong records must be refused'),
 refuted_if='the sum of the savings of the allowed forms is under 60 us a token (3840 us for 64 prompt tokens)',cpu_check=dict(log=H+'checkh.log'),simulator=dict(version='d6476e8ccf61',log=H+'replayh.log'),
 iron_rule=[['prove','--hw','3x_mi50_gfx906','--model','hy41_iq3s_tp3','--proposal','p.json']],
 risk=f'The forecasts lie on both sides of the line of 60: {ratio:.0f} by ratio, 39 in the simulator alone. Card 0 has the most heads; cards 1 and 2 have 21.')
json.dump(p,open(D+'proof.json','w'),indent=1)
q=dict(id='split-prefill-heads64',changes=[dict(op=k,before_us=round(v[0],1),after_us=round(v[1],1),before=dict(label='MEASURED',source='prefill/work/cards/v6-64-c0.log and v7-64-c0.log, 64 rows, card 0, one launch of a window or expert layer'),after=dict(label='DERIVED',source='times new / old in the simulator d6476e8ccf61 (replayh.log)'),launches_saved=0) for k,v in ops.items()],refuted_if='under 60 us a token less over the four products')
json.dump(q,open(D+'p.json','w'),indent=1); print(p['claim'],step)
