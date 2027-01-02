import json,os
L='prefill/work/cards/v7-128-c0.log'; S='pq/work/v10_5632.log (simulator 3d90b9a1ce3b)'
def ch(op,fmt,b,a,why,ls=0): return {"op":op,"format":fmt,"before_us":b,"after_us":a,"before":{"label":"MEASURED","source":L},"after":{"label":"DERIVED","source":why},"launches_saved":ls}
q='floor / 0.60; the largest product reaches 0.66 of the peak in '+S+', 1.24 lines of x per cycle'; e='scalar loads at 2.4 lines per cycle allow 0.64 of the peak, 0.50 assumed'
d='proofs/pq-even-v10'; os.makedirs(d,exist_ok=True)
ref='on card 0 at 128 rows the lists of window layer 2 and FFN layer 30 together take more than 5000 us (old 3163 + 3248 = 6411 in the run of 12-25 05:27, and old beside new in this run), or any list is outside 2e-6 against double, or RAS counters change'
json.dump({"id":"pq-even-v10","changes":[ch('q_a','Q8_0',96.6,91.,q),ch('attn_gate','Q8_0',531.4,497.,q),ch('q_b','Q8_0',232.2,185.,q),ch('attn_out','Q8_0',594.8,553.,q),ch('router','F32',352.,60.,'floor 30, one row per lane, at most 0.64 of the peak'),ch('routed_down','Q8_0',165.,150.,q),ch('routed_up','Q8_0',224.5,150.,q),
 ch('gate','IQ4_XS',703.,486.,e),ch('up','IQ4_XS',703.,486.,e),ch('down','IQ4_XS',802.,486.,e)],"refuted_if":ref},open(d+'/p.json','w'),indent=1)
json.dump({"claim":"Prefill products of a 128-row batch as even streams: every place on the card gets the same share, a wave waits for a column of x and only then asks for the next one, and dense Q8 products take two rows per lane, so each scalar load of x serves twice as many products. Experts, scores and values use the same loop, site joins read eight partial sums at a time. Sums keep FP32 and the order inside a part.",
 "mechanism":"parallelize","baseline_us":2059.0,"forecast_us":1500.0,
 "inputs":[{"value":2059.0,"label":"MEASURED","source":"pre3/work/account.log: kernels of "+L+" times layers, us per token, busiest card, without exchange"},
  {"value":2.4,"label":"MEASURED","source":"pq/work/INBOX.md 13:17 (lane pq2): most lines of 64 bytes per cycle that scalar loads deliver on the whole card; the old q_a + gate product reaches 2.36 (DERIVED from its MEASURED 627.9 us), so it is limited by them"},
  {"value":252.7,"label":"ESTIMATE","source":S+": 5632 x 3072 x 64 with two rows per lane needs 1.24 lines per cycle. One row per lane: 237.4 us SIMULATED but 2.64 lines per cycle, not reachable, at least 261 us"},
  {"value":0.64,"label":"DERIVED","source":"2.4 lines x 16 products per lane / 60 waves per cycle: limit of experts, scores and values, which keep one row per lane"}],
 "iron_rule":[["prove","--hw","3x_mi50_gfx906","--model","hy41_iq3s_tp3","--proposal","p.json"]],"refuted_if":ref,
 "impact":{"rows":128,"step_us_saved":559.0,"unit":"us per token, sum of kernels, without exchange"},
 "cpu_check":{"log":"pq/work/v10_cpu.log"},"simulator":{"version":"3d90b9a1ce3b","log":"pq/work/v10_sim.log"}},open(d+'/proof.json','w'),indent=1)
