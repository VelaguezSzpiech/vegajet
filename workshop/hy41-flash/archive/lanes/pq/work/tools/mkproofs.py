import json,os
L='prefill/work/cards/v7-128-c0.log'; SIM='pq/work/sim_tail_effect.log: same kernel, 960 groups 217.6 us (floor 151.9, 0.70 of the FP32 peak), 1056 groups 379.1 us'
def ch(op,fmt,b,a,why,ls=0): return {"op":op,"format":fmt,"before_us":b,"after_us":a,"before":{"label":"MEASURED","source":L},"after":{"label":"DERIVED","source":why},"launches_saved":ls}
P={
 'pq-even-q8':dict(claim='Dense products of a 128-row batch as one even stream of tiles: every group gets the same number of 64 x 64 x 32 tiles, whatever the shape. Today 960 wave slots run 1056, 1440, 2112 or 2496 equal groups, so the last round is mostly empty; and router and kv_a are cut into 24 chunks. All products that read the same input (q_a, gate, kv_a; router, routed_down, shared gate and up) share one launch.',
  mechanism='parallelize',baseline_us=906.0,forecast_us=575.0,
  changes=[ch('q_a','Q8_0',628*1024/6656,565*1024/6656,'floor / 0.70 + 3; '+SIM),ch('attn_gate','Q8_0',628*5632/6656,565*5632/6656,'floor / 0.70 + 3; '+SIM),ch('kv_a','Q8_0',241.5,55.,'floor 34 / 0.70, in the same launch',1),ch('q_b','Q8_0',232.2,162.,'floor 111 / 0.70 + 3'),ch('router','F32',352.,48.,'floor 30 / 0.70 + 3, in the same launch',1),ch('routed_down','Q8_0',165.,130.,'floor 91 / 0.70'),ch('routed_up','Q8_0',224.5,133.,'floor 91 / 0.70 + 3')],
  inputs=[(793.2+112.8,'MEASURED','pq/work/gaps128.log: Q8 and router, us per token over 42 layers, '+L),(0.70,'DERIVED',SIM),(385.1,'DERIVED','pq/work/gaps128.log: FP32 floor of the same products')],
  refuted='on card 0 at 64 rows the dense products of one window layer plus one FFN layer save less than 250 us, or relL2 > 1e-6 against double',impact=331.0),
 'pq-even-experts':dict(claim='All expert tasks of a direction (8, 4, 2 and 1 tokens) as one even stream in one launch, cut by cost. Today four launches one after the other, each with an uneven last round: up 804, 528, 240, 416 units on 240 groups; down 360 groups on 240 places, so 1.5 rounds.',
  mechanism='parallelize',baseline_us=707.4,forecast_us=555.0,
  changes=[ch('gate','IQ4_XS',703.,586.,'units / (240 x rounds) of each launch: 0.84, 0.73, 1.00, 0.87',2),ch('up','IQ4_XS',703.,586.,'units / (240 x rounds) of each launch: 0.84, 0.73, 1.00, 0.87',1),ch('down','IQ4_XS',802.,560.,'360 persistent groups on 240 places: 1206 units take 7 to 8 instead of 5.0 unit times',3)],
  inputs=[(707.4,'MEASURED','pq/work/gaps128.log: experts, us per token over 41 layers, '+L),(0.83,'DERIVED','share of busy places by counting units per group, ops/kernels/vj_hy41_prefill_expert.hip v7 and the task counts 201 132 60 104 of the log')],
  refuted='simulator, layer 30, 128 rows, same version for both: up + down together more than 1900 us (today 2208 on the card), or any bit different',impact=152.0),
}
for s,p in P.items():
    d='proofs/'+s; os.makedirs(d,exist_ok=True); json.dump({"id":s,"changes":p['changes'],"refuted_if":p['refuted']},open(d+'/p.json','w'),indent=1)
    json.dump({"claim":p['claim'],"mechanism":p['mechanism'],"baseline_us":p['baseline_us'],"forecast_us":p['forecast_us'],"inputs":[{"value":v,"label":l,"source":t} for v,l,t in p['inputs']],
      "iron_rule":[["prove","--hw","3x_mi50_gfx906","--model","hy41_iq3s_tp3","--proposal","p.json"]],"refuted_if":p['refuted'],"impact":{"rows":128,"step_us_saved":p['impact'],"unit":"us per token, sum of kernels, without exchange"},
      "cpu_check":{"none":"not built yet: this proof comes before the kernel; no card run may use it in this state"}},open(d+'/proof.json','w'),indent=1)
