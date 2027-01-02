#!/usr/bin/env bash
# benchC2: beat the benchC 65.4 t/s decode baseline by adding on top of the existing arms.
# Same harness as benchC (256-token synthetic prompt, --max-new 256, medians), same engine, same
# default context, so every number is directly comparable to the recorded C0..C7 set.
#   C7  MTP3 (the 65.4 baseline)          C8  C7 + MOE_OUT_4K (defined in benchC, never measured)
#   C5  MTP1 + MOE_OUT_4K (60.8)          C9  C8 + EXP_MODE=8
#   C12 MTP2 + MOE_OUT_4K                 C10 C8 + HIP_SWIGLU_FUSED
#   C13 C12 + EXP_MODE=8                  C11 C8 + LOOKUP
set -uo pipefail
: "${OUT:?Set fresh recorded output directory}"
: "${HSA_ENABLE_SDMA:?Caller must explicitly disable SDMA}"
[[ "$HSA_ENABLE_SDMA" = 0 ]]
HERE=/tmp/tb7/ornith-q36-trackB
. "$HERE/common.sh"
unset XENV STRATA_Q36_PIPE_HASH STRATA_Q36_PIPE_DEBUG STRATA_Q36_PIPE_SERIALIZE
unset STRATA_Q36_DTIME STRATA_Q36_MOE_OUT_4K STRATA_Q36_PIPELINE_UNSAFE
unset STRATA_Q36_PREFILL_PIPE STRATA_Q36_SPLIT_MMQ STRATA_Q36_LOOKUP
unset STRATA_EXP_MODE STRATA_HIP_SWIGLU_FUSED
TOK=$(python3 -c "print(','.join(str(1000+i*37) for i in range(256)))")
declare -A ENV ARG
ENV[C5]="STRATA_DENSE_MMQ=1 STRATA_Q36_MOE_OUT_4K=1";                              ARG[C5]="--mtp 1"
ENV[C7]="STRATA_DENSE_MMQ=1";                                                      ARG[C7]="--mtp 3"
ENV[C8]="STRATA_DENSE_MMQ=1 STRATA_Q36_MOE_OUT_4K=1";                              ARG[C8]="--mtp 3"
ENV[C9]="STRATA_DENSE_MMQ=1 STRATA_Q36_MOE_OUT_4K=1 STRATA_EXP_MODE=8";            ARG[C9]="--mtp 3"
ENV[C10]="STRATA_DENSE_MMQ=1 STRATA_Q36_MOE_OUT_4K=1 STRATA_HIP_SWIGLU_FUSED=1";   ARG[C10]="--mtp 3"
ENV[C11]="STRATA_DENSE_MMQ=1 STRATA_Q36_MOE_OUT_4K=1 STRATA_Q36_LOOKUP=1";         ARG[C11]="--mtp 3"
ENV[C12]="STRATA_DENSE_MMQ=1 STRATA_Q36_MOE_OUT_4K=1";                             ARG[C12]="--mtp 2"
ENV[C13]="STRATA_DENSE_MMQ=1 STRATA_Q36_MOE_OUT_4K=1 STRATA_EXP_MODE=8";           ARG[C13]="--mtp 2"
ARMS=${ARMS:-"C7 C8 C9 C10 C11 C12 C13 C5"}
ROUNDS=${ROUNDS:-2}
mkdir -p "$OUT"; res="$OUT/benchC2.tsv"; : > "$res"
for r in $(seq 1 "$ROUNDS"); do
  for a in $ARMS; do
    log="$OUT/benchC2-$a-r$r.log"
    [[ ! -e "$log" ]] || { echo "Refusing overwrite $log" >&2; exit 2; }
    run_engine "$log" ${ENV[$a]} -- --tokens "$TOK" --max-new 256 ${ARG[$a]}
    tg=$(tg_of "$log")
    printf '%s\t%s\t%s\t%s\n' "$a" "$r" "${tg:-NA}" \
      "$(grep -oE 'MTP [0-9]+ drafts: [0-9]+ of [0-9]+ accepted \([0-9]+%\)' "$log" | tail -1)" \
      | tee -a "$res"
  done
done
echo "== medians (arm tg  acceptance)"
python3 - "$res" <<'PY'
import sys, statistics as s, collections
rows = collections.defaultdict(list); acc = {}
for line in open(sys.argv[1]):
    f = line.rstrip('\n').split('\t')
    if len(f) < 3 or f[2] == 'NA':
        continue
    rows[f[0]].append(float(f[2]))
    if len(f) > 3 and f[3]:
        acc[f[0]] = f[3]
for a in sorted(rows):
    print(f'{a:4s} {s.median(rows[a]):6.1f} t/s   {acc.get(a, "-")}')
PY
echo BENCHC2_COMPLETE
