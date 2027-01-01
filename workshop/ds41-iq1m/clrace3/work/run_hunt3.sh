#!/bin/bash
# run_hunt3.sh   Hunt for the rare plain step that does not repeat (long3_m12k). One load, the same 191 words again and again from the same kept state, one row
# per step, every layer against pass 1 by checksums; pass 2 is the control with one flipped bit. See src/tools/iq_spec_hunt.hpp. No speed run.
# hunt3 = hunt2 with the corrected flagbeside (layer 13 kept the window row of layer 12) and with flagpeer; FLAGS=1 flagbeside, 2 flagpeer, 3 both.
# hunt2 against run_hunt1: only every tenth pass reads again; in half of the passes the host stops for 15 ms at changing places (STOP_US); half run with the switch flagbeside;
# same arm list as long3 (router of the next layer on card 2 loaded). SHORT=1: ends after 3 passes, for several starts in a row (a first arm exists once per load).
# KIND="exact: ..." from the supervisor. DRY=1: CPU checks only. Error counters of the cards (RAS) before and after stand in the output.
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; IQ=${IQ:-$W/b/c16/iq}; MODS=${MODS:-$W/mod/m18pf}; TEXT=${TEXT:-m12k}; TAG=${TAG:-hunt3_$TEXT}; L=${VJ_LANE:-clrace3}
S=${STATE:-/srv/dev-bulk/vj-ds41-swarm/clrace3-state/$([ $TEXT = m12k ] && echo n12k || echo $TEXT).state}
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf; PLACE=$P/dsdense/work/qual6/place/S315_draft240GiB.place
[ "$(git -C $P/clrace3/src rev-parse HEAD)" = "$(cat $W/b/c16/commit)" ] && [ ! -s $W/b/c16/diff ] || echo "note: build c16 is not from the committed HEAD"
"$W/b/c16/test_spec_long" "$W/long/${TEXT}_on" "$S" # state, checksum and places, before any card is asked for
for k in prepare_pf post_y_pf; do [ -s "$MODS/vj_ds41_iq1m_$k.hsaco" ] || { echo "$k is missing in $MODS"; exit 2; }; done
if [ "${DRY:-0}" != 1 ]; then if [ -n "${KIND:-}" ]; then WHY=(-m "$KIND"); elif [ -n "${PROOF:-}" ]; then WHY=(-p "$PROOF"); else echo "set PROOF or KIND (reason for the gate)"; exit 2; fi; fi
CMD=(env VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_FLOW_OPT=0x20005f5b5ffa VJ_SPEC_OPT_M1=0x2000df597ffa VJ_SPEC_OPT_M6=0x20005f5b5ffa
  VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_STEP_LOG=1 VJ_SPEC_FULL_LOGITS=0 VJ_SPEC_HUNT=1 VJ_SPEC_HUNT_FLAGS=${FLAGS:-3} VJ_SPEC_REPORT_DIFF=1 VJ_SPEC_TIE_CHECK=1 VJ_SPEC_ROTATE=1 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1
  VJ_SPEC_LONG=$W/long/${TEXT}_on VJ_SPEC_LONG_STATE=$S VJ_SPEC_LONG_AT="${AT:-12480}" VJ_SPEC_LONG_END=${END:-275} VJ_SPEC_HUNT_STOP_US=${STOP_US:-15000} VJ_SPEC_HUNT_PASSES=$([ "${SHORT:-0}" = 1 ] && echo 3 || echo 400)
  VJ_SPEC_PROMPTS=prose1 VJ_SPEC_ARMS=${ARMS:-37,41,44,45} VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin
  VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3 VJ_SPEC_BIAS=$P/dshead/work/tables VJ_SPEC_BODY_MODS=$W/mods/body_v9 VJ_SPEC_HEAD_MODS=$W/mods/head_v12
  "$IQ" --no-fallback --spec "$M" "$PLACE" "$MODS" "$P/accept/work/prompts_c2_staging.txt" ${WORDS:-192})
python3 -I "$P/preflight.py" "${CMD[@]}"
env -u VJ_ALLOW_GPU VJ_SPEC_DRY=1 "${CMD[@]}" 2>&1 | grep -E "KERNEL FILES|SPEC ARMS|refused|DERIVED rows" || { echo "dry run of the whole command failed"; exit 1; } # every arm, one to six rows, three cards
if [ "${DRY:-0}" = 1 ]; then exit 0; fi
ras() { for f in /sys/class/drm/card*/device/ras/*_err_count; do echo "$1 $(echo $f | grep -o "card[0-9]*") $(basename $f _err_count) $(tr "\n" " " < $f)"; done | grep -vE "ue: 0 +ce: 0 +(de: 0 *)?$" || echo "RAS $1: all counters 0"; }
rc=0; ras before
VJ_LANE=$L VJ_BATCH=0 "$P/card.sh" -d "Looks for a rare calculation step that gives another result when repeated: the same 191 words again and again, each layer compared" "${WHY[@]}" -c 0,1,2 -t 300 "$TAG" -- "${CMD[@]}" 2>&1 | tail -n 15 || rc=$?
ras after
grep -E "HUNT|MEASURED SPEC LONG" "$P/$L/work/cards/$TAG.log" | grep -v "HUNT stop" | tail -n 80 || true
exit $rc
