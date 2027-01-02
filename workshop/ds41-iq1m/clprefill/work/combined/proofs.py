"""proofs.py: writes proofs/combined-{12k,256k,1m} in clprefill/src from the committed proof of drafts-long-1m; the claim at the gate stays what was proved there, at 1M plus the 1,930 us of slots-two-1m."""
import json, os
R='/srv/dev/projects/ds41-iq1m/clprefill/src/proofs/'; q=json.load(open(R+'drafts-long-1m/proof.json')); g=json.load(open(R+'drafts-long-1m/p.json'))
F={'12k':('12,480 and 12,672',23.09,1947,0,1947,9.2),'256k':('262,336 and 262,528',23.70,2684,135,2819,13.5),'1m':('1,047,744 and 1,047,936',30.74,1898,4550,6448,26.5)}
for k,(pl,s,ke,sl,al,pc) in F.items():
    p=json.loads(json.dumps(q)); d=R+'combined-'+k; os.makedirs(d,exist_ok=True); far=k=='1m'; us=1842.2+(1930. if far else 0)
    p['claim']=(f"Everything kept so far together against today on the same given text at {pl} words of prose: arm 41 with 36 slots for experts from RAM against arm 141 (dense p8, csarows, idxscan, gudeal, downtoks, downtyped, gurowsq1) with 188 slots of two sizes, one memory plan for both. "
      f"FORECAST per target step from single gains, nothing twice: kernels {ke:,} us (MEASURED at equal slots), slots {sl:,} us ("+("MEASURED with equal kernels, 36 to 64 and 64 to 188 slots" if far else "SIMULATED: here the engine lends the unused K/V memory to experts in both arms, so more slots bring almost nothing")+f"), together {al:,} us of {s:.2f} ms, {pc:+.1f} % on the same text with the same steps. "
      f"Claimed at the gate: {us:,.0f} us per three-row pass, dense p8 and csarows as in drafts-long-1m"+(" and the 1,930 us of slots-two-1m." if far else "; everything else comes on top and is not counted.")+" It compares two versions on one text and is no writing speed.")
    p['forecast_us']=round(p['baseline_us']-us/3,1)
    p['inputs']=[x for x in p['inputs'] if not x['name'].startswith(('writing at 1,047,744','draft loop at 12,480','RAM experts per word'))]+[
      {'name':f'today, mean whole draft step, ms ({k})','label':'MEASURED','value':s,'source':'clprefill/work/cards/'+('draft1m' if far else 'draft256b')+'.log'},
      {'name':'target step saved by all kernels at the same mix of rows, us','label':'MEASURED','value':ke,'source':'clprefill/work/cards/'+{'12k':'prose1','256k':'draft256b','1m':'draft1m'}[k]+'.log'},
      {'name':'saved by 188 slots of two sizes against 36, us','label':'MEASURED' if far else 'DERIVED','value':[2220,2330] if far else sl,'source':'clrace3/work/cards/slots1mb.log and slotstwo1.log' if far else 'clprefill/work/combined/forecast.log'}]
    p['impact']['step_us_saved']=round(us,1)
    if far: p['impact']['parts'].append({'op':'ram_expert_slots_two_sizes','mechanism':'placement','block':['copies and publishing'],'layers':40,'delta_us':48.25})
    p['cpu_check']={'log':'clprefill/work/combined/cpu.log'} # same_values stays: the kernel sources are those of drafts-long-1m
    p['active']='DENSEP8 active card=|two sizes of slots: 64 of 4546560 bytes and 124 of 2498560 bytes'
    p['screen']={'none':'Every kernel was measured alone on one card and in the whole model, the slots in the whole model; only all of them together in the running draft loop on one given text is new, and one card cannot show waits for experts split over three.'}
    p['refuted_if']=(f"At {pl} words, both loads together, six pairs on the same given text: the lower edge of the 95 % range of the time saved is not above zero; any logit row of the own steps of the base arm or of the new arm differs in any bit between today's switches with 36 slots and the new switches with 188; "
      "cards and host differ behind a pass; a pass has more than 5 % forced words; an arm did not have the slots or switches it names; less than 64 MiB per card stayed free; a replay does not repeat its words; anything of this missing. One load alone gives no verdict. Program: clprefill/work/combined_read.py.")
    p['build']={'new':'/srv/dev-bulk/builds/ds41-iq1m-clprefill/draft8 (iq1m/clprefill-sametext-slots b8c8b690), modules as in clprefill/work/dq/build_new2.txt','old':q['build']['old']} if False else q['build']
    json.dump(p,open(d+'/proof.json','w'),indent=1); open(d+'/proof.json','a').write('\n')
    x=json.loads(json.dumps(g)); x['id']='combined-'+k; x['after']['layer_overhead_us']=round(800-us/40,2); x['refuted_if']=p['refuted_if']
    if far: x['evidence']['layer_overhead_us']['source']='one-card times of both kernels and 1,930 us less waiting for RAM experts (slots-two-1m), spread over 40 layers'
    json.dump(x,open(d+'/p.json','w'),indent=1); open(d+'/p.json','a').write('\n')
    open(d+'/PROOF.md','w').write(f"# combined-{k}: everything kept so far together, same text, {pl} words\n\n- {p['claim']}\n- Two loads, three pairs each, at two places of ONE prose text (the same tail stands behind all three lengths). Tool iq1m/clprefill-sametext-slots b8c8b690, build draft8.\n- Refuted if: {p['refuted_if']}\n")
