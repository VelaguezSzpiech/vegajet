#!/bin/bash
# Trace run (no speed claim) of real draft loop steps on staging f0ea58e1 (mega6 + mixpair + flat)
# Produces a per-packet GPU/host timeline in the EXACT same layout as clmega/work/traces/mega8-trace-p1200.tsv
# plus SPEC DIAG lines (target_no_engram_ms, cold_misses, aql_hit, opt_m1/opt_m6, ordered).
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m
W=$P/accept/work
NAME="${1:-spec_trace_m9_p1}"
PROMPTS="${VJ_SPEC_PROMPTS:-prose1,prose2}"
ARMS="${VJ_SPEC_ARMS:-5}"
N="${N:-40}"
FULL_LOGITS="${VJ_SPEC_FULL_LOGITS:-0}"
TL="$W/traces/${NAME}.tsv"
mkdir -p "$W/traces"
rm -f "$TL"

CMD=(env
  VJ_IQ_VERIFY_FLOW=1
  VJ_CODE_BOTH=1
  VJ_FLOW_KA_VRAM=pool
  VJ_IQ_PLANAR=0
  VJ_IQ_PLANAR_Q1=0
  VJ_FLOW_OPT=0xe4b5ffe
  VJ_SPEC_OPT_M1=0xe497ffe
  VJ_SPEC_OPT_M6=0xe4b5ffe
  VJ_SPEC_FULL_LOGITS="$FULL_LOGITS"
  VJ_SPEC_REPORT_DIFF=1
  VJ_STEP_TIMELINE=1
  VJ_STEP_TIMELINE_FILE="$TL"
  VJ_SPEC_DRAFT=dspark
  VJ_SPEC_PROMPTS="$PROMPTS"
  VJ_SPEC_ARMS="$ARMS"
  VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214
  VJ_SPEC_HASH="$P/cldraft/src/tests/data/engram_hash_tables.bin"
  VJ_IQ_CARD_LIMIT_GIB=31.5
  VJ_SPEC_DRAFT_BYTES=2480000000
  VJ_SPEC_PACK=/srv/ai/work/ds41-1214-dspark-q3
  VJ_SPEC_BIAS="$P/dshead/work/tables"
  VJ_SPEC_BODY_MODS="$P/dspark/work/mods/body"
  VJ_SPEC_HEAD_MODS="$P/accept/work/mods/head"
  "$W/b/c3/iq" --no-fallback --spec
  /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
  "$P/dsdense/work/qual6/place/S315_draft240GiB.place"
  "$P/clmega/work/mod/m9"
  "$P/draft/prompts.txt" "$N"
)

if [[ "${DRY:-0}" == "1" ]]; then
  python3 -I "$P/preflight.py" "${CMD[@]}"
  exit 0
fi

python3 -I "$P/preflight.py" "${CMD[@]}"
until awk '/MemAvailable/{exit !($2 >= 40*1048576)}' /proc/meminfo; do sleep 5; done
VJ_LANE=accept VJ_BATCH=0 "$P/card.sh" \
  -d "Records a per-packet GPU and host timeline of real one-row and six-row draft steps on staging to explain the 41 to 48 ms step gap block by block" \
  -m "exact: timeline of real draft step on staging f0ea58e1 next to mega8 trace with top-2 margins, no speed claim" \
  -c 0,1,2 -t 240 "$NAME" -- "${CMD[@]}" 2>&1 | tail -n 150
