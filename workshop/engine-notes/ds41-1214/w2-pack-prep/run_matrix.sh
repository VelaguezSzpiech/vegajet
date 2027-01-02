#!/usr/bin/env bash
# Reproduce every number in PREP_REPORT.md. CPU only, nice'd, no device access of any kind.
#
# Each pack is built once and then verified with exactly the flags that built it, because the verifier
# re-derives the plan from the source: a pack whose recipe is not restated cannot be verified.
set -uo pipefail
WORK=$(cd "$(dirname "$0")" && pwd)
PK="$WORK/build-cpu/vj_fp8_pack"
GEN="$WORK/src/tools/vj_tiny_struct_gen.py"
SCORE="$WORK/src/tools/vj_expert_score_ds41.py"
T4="$WORK/tiny-ds41-1214"          # expert bank stored block-FP4 + UE8M0 (production shape)
T8="$WORK/tiny-ds41-1214-fp8bank"  # expert bank stored blockwise FP8 (rotation's real use case)
LOGS="$WORK/logs"
SC="$WORK/tiny-scores.json"
EXT="--external-min-bytes 262144"
mkdir -p "$LOGS"
rc_all=0

step() { echo "== $*"; }

pack() {  # pack <twin> <dir> <logname> <flags...>
    local twin=$1 dir=$2 log=$3; shift 3
    nice -n 10 "$PK" "$twin" --out "$WORK/$dir" "$@" --threads 8 --metrics full > "$LOGS/$log.log" 2>&1
    local rc=$?
    echo "   $dir: rc=$rc  $(grep -E '^relative L2' "$LOGS/$log.log" | tr -s ' ')"
    [ $rc -eq 0 ] || rc_all=1
}

verify() {  # verify <twin> <dir> <logname> <flags...>
    local twin=$1 dir=$2 log=$3; shift 3
    nice -n 10 "$PK" "$twin" --out "$WORK/$dir" "$@" --verify-pack --stride 1 --wx > "$LOGS/$log.verify.log" 2>&1
    local rc=$?
    echo "   $dir verify: rc=$rc  $(grep -E '^end2end relL2' "$LOGS/$log.verify.log" | tr -s ' ')"
    [ $rc -eq 0 ] || rc_all=1
}

step "1. twins"
nice -n 10 python3 "$GEN" --spec "$WORK/tiny-spec.json" --out "$T4" | sed 's/^/   /'
nice -n 10 python3 "$GEN" --spec "$WORK/tiny-spec-fp8bank.json" --out "$T8" | sed 's/^/   /'

step "2. FP4-UE8M0 decode against the independent numpy oracle"
nice -n 10 "$PK" "$T4" --dump-fp32 "model.layers.0.mlp.experts.0.w1.weight=$LOGS/fp4_cpp.f32" > "$LOGS/fp4_dump.log" 2>&1
if cmp -s "$LOGS/fp4_cpp.f32" "$T4/reference_fp32.bin"; then
    echo "   byte-identical: C++ decode == numpy decode ($(stat -c%s "$LOGS/fp4_cpp.f32") bytes)"
else
    echo "   MISMATCH"; rc_all=1
fi

step "3. expert scores (zero-shot: router activation mass x expert output energy)"
nice -n 10 python3 "$SCORE" "$T4" --out "$SC" --keep-fraction 5/12 --probe-tokens 512 > "$LOGS/score.log" 2>&1
echo "   rc=$? $(tail -1 "$LOGS/score.log")"

step "4. packs on the FP4 bank (production shape)"
pack "$T4" pack-b         b_pack         --recipe b --expert-keep-list "$SC" $EXT
pack "$T4" pack-b-fwht    b_fwht_pack    --recipe b --fwht --expert-keep-list "$SC" $EXT
# recipe a keeps 1/2 of the bank by its own preset (no scores file: breadth over per-expert ranking)
pack "$T4" pack-a         a_pack         --recipe a $EXT
pack "$T4" pack-a-fwht    a_fwht_pack    --recipe a --fwht $EXT
pack "$T4" pack-flat-q2   flat_q2_pack   --recipe none --keep-fraction 1 $EXT

step "5. packs on the FP8 bank (rotation's real use case)"
pack "$T8" pack-8b-fwht  8b_fwht_pack   --recipe b --expert-keep-list "$SC" $EXT
pack "$T8" pack-8b-flat  8b_flat_pack   --recipe b --no-fwht --expert-keep-list "$SC" $EXT

step "6. verify every pack against its source"
verify "$T4" pack-b        b_pack        --recipe b --expert-keep-list "$SC" $EXT
verify "$T4" pack-b-fwht   b_fwht_pack   --recipe b --fwht --expert-keep-list "$SC" $EXT
verify "$T4" pack-a        a_pack        --recipe a $EXT
verify "$T4" pack-a-fwht   a_fwht_pack   --recipe a --fwht $EXT
verify "$T4" pack-flat-q2  flat_q2_pack  --recipe none --keep-fraction 1 $EXT
verify "$T8" pack-8b-fwht  8b_fwht_pack  --recipe b --expert-keep-list "$SC" $EXT
verify "$T8" pack-8b-flat  8b_flat_pack  --recipe b --no-fwht --expert-keep-list "$SC" $EXT

step "7. payload index: write then audit"
nice -n 10 "$PK" "$T4" --out "$WORK/pack-b" --recipe b --expert-keep-list "$SC" $EXT --write-index \
    > "$LOGS/b_write_index.log" 2>&1; echo "   write-index rc=$?"
nice -n 10 "$PK" "$T4" --out "$WORK/pack-b" --recipe b --expert-keep-list "$SC" $EXT --verify-index \
    > "$LOGS/b_verify_index.log" 2>&1; echo "   verify-index rc=$?"
sed -n '2,6p' "$LOGS/b_verify_index.log" | sed 's/^/   /'

step "8. manifest rebuild from the source"
nice -n 10 "$PK" "$T4" --out "$WORK/pack-b" --recipe b --expert-keep-list "$SC" $EXT --rebuild-manifest \
    > "$LOGS/b_rebuild.log" 2>&1; echo "   rebuild-manifest rc=$?"

step "9. independent pruning audit (python: pack.idx + pack.json against the source shards)"
nice -n 10 python3 "$WORK/check_pack.py" --source "$T4" --pack "$WORK/pack-b" --scores "$SC" \
    > "$LOGS/prune_audit.log" 2>&1; echo "   audit rc=$?"; sed 's/^/   /' "$LOGS/prune_audit.log"

step "10. a transposed router gate is refused, not packed"
rm -rf "$WORK/tiny-tgate"
nice -n 10 python3 "$GEN" --spec "$WORK/tiny-spec-tgate.json" --out "$WORK/tiny-tgate" > /dev/null 2>&1
nice -n 10 "$PK" "$WORK/tiny-tgate" --out "$WORK/logs/pack-tgate" --keep-fraction 5/12 $EXT \
    > "$LOGS/tgate.log" 2>&1
echo "   rc=$? (1 = refused, as intended)"; tail -1 "$LOGS/tgate.log" | sed 's/^/   /'

step "11. memory ceiling on production-shaped tensors (2304x5120 experts, 30 conversions)"
if [ ! -d "$WORK/tiny-wide24" ]; then
    nice -n 10 python3 "$GEN" --spec "$WORK/tiny-spec-wide24.json" --out "$WORK/tiny-wide24" > /dev/null 2>&1
fi
for t in 4 8; do
    /usr/bin/time -v nice -n 10 "$PK" "$WORK/tiny-wide24" --out "$WORK/logs/pack-wide$t" --recipe b \
        --external-min-bytes 1048576 --threads "$t" --metrics full > "$LOGS/wide$t.log" 2>&1
    printf "   threads %s: peak RSS %s KB\n" "$t" \
        "$(grep "Maximum resident" "$LOGS/wide$t.log" | grep -oE '[0-9]+')"
done

step "12. privacy audit"
( cd "$WORK/src" && bash tools/privacy_audit.sh > "$LOGS/privacy.log" 2>&1 ); echo "   privacy rc=$?"
tail -2 "$LOGS/privacy.log" | sed 's/^/   /'

exit $rc_all
