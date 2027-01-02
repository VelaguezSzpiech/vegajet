#!/bin/bash
# draft1.sh NAME [ENV=..]...  real DSpark draft on the real model: plain, depth 5, depth 2, chosen depth; code1 and prose1, 96 tokens
W=/srv/dev/projects/ds41-iq1m/cldraft/work; D=/srv/dev/projects/ds41-iq1m; n=$1; shift
BIN=$W/iq3 PROMPTS=$W/all_prompts.txt PLACE=$D/dsdense/work/qual6/place/S315_draft240GiB.place T=${T:-280} $W/spec3.sh $n ${N:-96} VJ_IQ_CARD_LIMIT_GIB=31.5 \
 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$D/dshead/work/tables \
 VJ_SPEC_BODY_MODS=$W/mods/body VJ_SPEC_HEAD_MODS=$W/mods/head "$@"
