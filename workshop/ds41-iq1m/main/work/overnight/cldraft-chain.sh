#!/bin/bash
# Prepared runs of cldraft: repeatability, real draft (strict), real draft with the fast one-row kernels.
S=/srv/dev/projects/ds41-iq1m/main/work/overnight/submit.sh; C=/srv/dev/projects/ds41-iq1m/cldraft/work/cards; export T=290
X="VJ_FLOW_DENSE_M1=0 VJ_FLOW_GU_ROW1=0 VJ_FLOW_CSA_M1=0 VJ_FLOW_CSA_T3=0"
VJ_DESC="Checks that one decoding step gives the same bits whatever is cached and however many rows run, before and after fixing the order of the expert sum" $S cldraft rep2 draft1.sh rep2 VJ_SPEC_DRAFT=repeat VJ_SPEC_PROMPTS=code1 VJ_SPEC_REPEAT=code1full $X &
sleep 5
VJ_DESC="First decoding of code and prose with the real draft model, compared token by token with decoding without drafts" $S cldraft draft2 draft1.sh draft2 VJ_SPEC_DRAFT=dspark VJ_SPEC_PROMPTS=code1,prose1 VJ_IQ_EXPERT_ORDER=1 $X &
wait
grep -q 'SPEC.*tok/s' $C/draft2.log || { echo "real draft gave no speed line: fast run not submitted"; exit 1; }
VJ_DESC="Measures the speed with the real draft model on code and prose against decoding without drafts, using the fastest single-token programs" $S cldraft draft3 draft1.sh draft3 VJ_SPEC_DRAFT=dspark VJ_SPEC_PROMPTS=code1,prose1 VJ_IQ_EXPERT_ORDER=1
