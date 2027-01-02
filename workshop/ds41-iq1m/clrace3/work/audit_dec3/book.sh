#!/bin/bash
# book_dec3.sh IQ : dry runs of main() for the memory kept free beside the experts and for what must be refused before any card. rc=1 = something else happened.
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; D=$T/dec3b; S=$T/dec3; IQ=${1:?program}; bad=0; X=$(mktemp -d /srv/dev-bulk/builds/ds41-iq1m-clrace3/tmp/bookXXXX); P=/srv/dev/projects/ds41-iq1m
eval "$(grep -E '^(B|F|A)=' $T/check_dec3.sh | sed "s#\$W#$P/clrace3/work#g")"
sp(){ env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 $B $F VJ_SPEC_ARMS=41,41 "$@" $IQ $A $D/mod $P/accept/work/prompts_c2_staging.txt 192; }
ch(){ env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 $B $F VJ_CHAT="a1,a2" VJ_CHAT_READ=tile VJ_CHAT_CHECK=0 VJ_SPEC_LONG_END=285 "$@" $IQ ${A/--spec/--chat} $D/mod $P/clctx/work/chat/messages.txt 200; }
t(){ local what=$1 rc=$2 has=$3; shift 3; "$@" > $X/o 2>&1; local q=$?; if [ $q = $rc ] && grep -qE "$has" $X/o; then echo "PASS $what: rc=$q, $(grep -m1 -oE "$has" $X/o)"; else echo "FAIL $what: rc=$q, $(grep -m1 -E 'external=|refused' $X/o | cut -c1-200)"; bad=1; fi; }
t "chat" 0 'external=938000000 ' ch; t "--spec" 0 'external=900000000 ' sp; t "--spec with auto" 0 'external=209715200 ' sp VJ_IQ_CACHE_SLOTS=auto
t "chat with auto" 2 'refused before KFD: VJ_IQ_CACHE_SLOTS=auto is for --spec' ch VJ_IQ_CACHE_SLOTS=auto; t "--spec with auto, draft size unknown" 2 'refused before KFD: VJ_IQ_CACHE_SLOTS=auto is for --spec' sp VJ_IQ_CACHE_SLOTS=auto VJ_SPEC_DRAFT_BYTES=
t "chat on a given text" 2 'VJ_SPEC_SAMETEXT is a measurement' ch VJ_SPEC_SAMETEXT=plain; t "chat with slot list" 2 'VJ_SPEC_SLOTS is a measurement' ch VJ_SPEC_SLOTS=36; t "VJ_IQ_DENSE_R64=1" 2 'VJ_IQ_DENSE_R64 does not exist' sp VJ_IQ_DENSE_R64=1
t "bit without a name, one row" 2 'unknown:0x10000000000' sp VJ_SPEC_OPT_M1=0x2100df597ffa; t "bit without a name, more rows, chat" 2 'unknown:0x10000000000' ch VJ_SPEC_OPT_M6=0x21005f5b5ffa
t "chat, normal prompt math" 0 'external=938000000 ' ch VJ_IQ_PROMPT8=0
# what this environment takes away from the engine (audit of ed3ee580)
for r in sp ch; do for x in VJ_IQ_VERIFY_FLOW= VJ_IQ_VERIFY_FLOW=0 VJ_CODE_BOTH= VJ_CODE_BOTH=0 VJ_IQ_PLANAR=1 VJ_IQ_PLANAR_Q1=1 VJ_IQ_EXPERT_ORDER=0 VJ_IQ_M6_ROUTED_MODE=one_row_m1; do t "$r $x" 2 "refused before KFD: .*need .*${x%%=*}" $r $x; done; done
t "staging, any expert order" 0 'DECODE SWITCHES one row 0x2000df597ffa' sp VJ_IQ_EXPERT_ORDER=0 VJ_SPEC_OPT_M1=staging VJ_SPEC_OPT_M6=staging; t "staging without code in card memory" 2 'codevram.*VJ_CODE_BOTH=1' sp VJ_CODE_BOTH= VJ_SPEC_OPT_M1=staging VJ_SPEC_OPT_M6=staging
t "repeat check, other layout" 2 'VJ_IQ_PLANAR=0' sp VJ_SPEC_DRAFT=repeat VJ_IQ_PLANAR=1
for r in sp ch; do t "$r line for one row" 0 'DECODE SWITCHES one row 0x7422000df597ffa .default ship-row1.: .*rawsel' $r; t "$r line for more rows" 0 'DECODE SWITCHES 2 to 6 rows 0x476228125f5b5ffa .default ship-rows.: .*gudeal' $r; t "$r line for VJ_FLOW_OPT" 0 'DECODE SWITCHES VJ_FLOW_OPT=0x20005f5b5ffa is given' $r; done
t "arm 141 without named sets" 2 'arms from 100 on need VJ_SPEC_OPT_M1 and VJ_SPEC_OPT_M6' sp VJ_SPEC_ARMS=41,141 VJ_IQ_DENSE_P8=3; t "arm 141, only one named" 2 'arms from 100 on need VJ_SPEC_OPT_M1' sp VJ_SPEC_ARMS=41,141 VJ_IQ_DENSE_P8=3 VJ_SPEC_OPT_M1=staging
t "arm 141 with named sets" 0 'external=' sp VJ_SPEC_ARMS=41,141 VJ_IQ_DENSE_P8=3 VJ_SPEC_OPT_M1=staging VJ_SPEC_OPT_M6=staging; t "arm 141 adds gudeal, any expert order" 2 'arms from 100 on: .*gudeal.*VJ_IQ_EXPERT_ORDER' sp VJ_SPEC_ARMS=41,141 VJ_IQ_DENSE_P8=3 VJ_IQ_EXPERT_ORDER=0 VJ_SPEC_OPT_M1=staging VJ_SPEC_OPT_M6=staging
D0=$D; D=$X/miss; mkdir -p $D/mod; ln -s $D0/mod/* $D/mod/; rm $D/mod/vj_ds41_iq1m_gu_deal_f32_iq1s.hsaco; for k in none repeat dspark; do t "gu_deal missing, draft $k" 2 'KERNEL FILES: .*' sp VJ_SPEC_DRAFT=$k; done; t "gu_deal missing, staging, draft none" 0 'external=' sp VJ_SPEC_DRAFT=none VJ_SPEC_OPT_M1=staging VJ_SPEC_OPT_M6=staging; D=$D0
rm -rf $X; exit $bad
