#!/bin/bash
# book_dec2.sh IQ : dry runs of main() for the memory kept free beside the experts and for what must be refused before any card. rc=1 = something else happened.
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; D=$T/dec2b; S=$T/dec2; IQ=${1:?program}; bad=0; X=$(mktemp -d /srv/dev-bulk/builds/ds41-iq1m-clrace3/tmp/bookXXXX); P=/srv/dev/projects/ds41-iq1m
eval "$(grep -E '^(B|F|A)=' $T/check_dec2.sh | sed "s#\$W#$P/clrace3/work#g")"
sp(){ env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 $B $F VJ_SPEC_ARMS=41,41 "$@" $IQ $A $D/mod $P/accept/work/prompts_c2_staging.txt 192; }
ch(){ env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 $B $F VJ_CHAT="a1,a2" VJ_CHAT_READ=tile VJ_CHAT_CHECK=0 VJ_SPEC_LONG_END=285 "$@" $IQ ${A/--spec/--chat} $D/mod $P/clctx/work/chat/messages.txt 200; }
t(){ local what=$1 rc=$2 has=$3; shift 3; "$@" > $X/o 2>&1; local q=$?; if [ $q = $rc ] && grep -qE "$has" $X/o; then echo "PASS $what: rc=$q, $(grep -m1 -oE "$has" $X/o)"; else echo "FAIL $what: rc=$q, $(grep -m1 -E 'external=|refused' $X/o | cut -c1-200)"; bad=1; fi; }
t "chat" 0 'external=938000000 ' ch; t "--spec" 0 'external=900000000 ' sp; t "--spec with auto" 0 'external=209715200 ' sp VJ_IQ_CACHE_SLOTS=auto
t "chat with auto" 2 'refused before KFD: VJ_IQ_CACHE_SLOTS=auto is for --spec' ch VJ_IQ_CACHE_SLOTS=auto; t "--spec with auto, draft size unknown" 2 'refused before KFD: VJ_IQ_CACHE_SLOTS=auto is for --spec' sp VJ_IQ_CACHE_SLOTS=auto VJ_SPEC_DRAFT_BYTES=
t "chat on a given text" 2 'VJ_SPEC_SAMETEXT is a measurement' ch VJ_SPEC_SAMETEXT=plain; t "chat with slot list" 2 'VJ_SPEC_SLOTS is a measurement' ch VJ_SPEC_SLOTS=36; t "VJ_IQ_DENSE_R64=1" 2 'VJ_IQ_DENSE_R64 does not exist' sp VJ_IQ_DENSE_R64=1
t "bit without a name, one row" 2 'unknown:0x10000000000' sp VJ_SPEC_OPT_M1=0x2100df597ffa; t "bit without a name, more rows, chat" 2 'unknown:0x10000000000' ch VJ_SPEC_OPT_M6=0x21005f5b5ffa
t "chat, normal prompt math" 0 'external=938000000 ' ch VJ_IQ_PROMPT8=0
rm -rf $X; exit $bad
