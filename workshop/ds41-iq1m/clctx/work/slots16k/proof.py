#!/usr/bin/env python3
"""proof.py: writes clctx/src/proofs/chat-slots-1m; the numbers are those of forecast.log."""
import json
from pathlib import Path
D=Path('/srv/dev/projects/ds41-iq1m/clctx/src/proofs/chat-slots-1m'); D.mkdir(exist_ok=True); s=3517.0; base=13908.907889629425
ref=("Same text, same steps, a chat at 1,047,744 words, today's 36 slots against 64 full + 192 small ones in the tile memory, four pairs: the lower edge of the 95 % range of the time saved is not above zero; or any logit bit of the steps of either arm differs with the other number of slots; "
"or an expert is still read from the tile memory after it was taken back, or the first tile of the next chat is not bit-equal to that of a fresh chat; or the memory in use on a card grows; or a copy into a slot runs while the tiles write.")
p={'claim':"Chat past 16,384 words, where the tiles refuse: their private memory (466,427,904 bytes per card) and the Engram matrices (144,179,200) become 28 full + 192 small slots for experts from RAM, no byte more is allocated, the 1 GiB of the runtime and the 92 MB under the card limit are not touched. FORECAST at 1,047,744 words 3,517 us per step, "
"MEASURED in combined-1m for 437 MB of slots against 36 (here 607 MB; the rest is not claimed). ONLY near 1M: 693 us MEASURED at 262,336 and 1,081 at 12,480 words with the same slots, because the unused K/V memory is lent as slots there already.",
'baseline_us':base,'forecast_us':base-s/3,'inputs':[{'name':'wait for RAM experts per draft step, 36 slots and 64+124, us, at 12,480, 262,336 and 1,047,744 words','label':'MEASURED','value':[[2207,1126],[1801,1109],[5506,1989]],'source':'clprefill/work/cards/comb12_*, comb256_*, comb1m_*.log; clctx/work/slots16k/forecast.log'},
{'name':'bytes per card: private, Engram matrices','label':'DERIVED','value':[466427904,144179200],'source':'TILE MEMORY lines of the chat start on the mock device, clctx/work/slots16k/forecast.py'}],
'iron_rule':[['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']],
'impact':{'rows':3,'parts':[{'op':'ram_expert_slots_tile_memory','mechanism':'placement','block':['copies and publishing'],'layers':40,'delta_us':s/40}],'step_us_saved':s},
'cpu_check':{'none':'nothing is built yet: this proof decides whether the code is written; the CPU tests come with it'},'active':'TILE SLOTS open','refuted_if':ref}
j={'id':'chat-slots-1m','before':{'rows':3,'layer_overhead_us':800.0},'after':{'rows':3,'layer_overhead_us':800-s/40},'evidence':{'rows':{'label':'DERIVED','source':'median of the draft passes'},'layer_overhead_us':{'label':'DERIVED','source':'3,517 us less waiting for RAM experts (combined-1m), spread over 40 layers'}},'refuted_if':ref}
(D/'proof.json').write_text(json.dumps(p,indent=1)+'\n'); (D/'p.json').write_text(json.dumps(j,indent=1)+'\n'); (D/'PROOF.md').write_text('# chat-slots-1m: tile memory as expert slots in a chat past 16,384 words (NOT BUILT)\n\n- '+p['claim']+'\n- Refuted if: '+ref+'\n')
