#!/usr/bin/env bash
# Run only inside an authorized, recorded exclusive GPU window.
# No hash, pipe-debug, profiler or serialized-pipeline instrumentation.
set -euo pipefail
: "${OUT:?Set a fresh output directory for this recorded run}"
source /tmp/tb7/ornith-q36-trackB/common.sh
unset STRATA_Q36_PIPE_HASH STRATA_Q36_PIPE_DEBUG STRATA_Q36_PIPE_SERIALIZE
unset STRATA_Q36_PREFILL_PIPE STRATA_Q36_SPLIT_MMQ XENV
P=$(python3 -c 'print(",".join(str(3000+(i*7919)%90000) for i in range(4096)))')
for c in 512 1024; do
  for mmq in 0 1; do
    for mtp in 0 3; do
      stem="$OUT/parity-c$c-mmq$mmq-mtp$mtp"
      for pipe in 0 1; do
        log="$stem-pipe$pipe.log"
        test ! -e "$log" || { echo "Refusing overwrite: $log" >&2; exit 2; }
        extra=()
        # Dump only for the non-speculative numerical comparison. The MTP3
        # comparison below runs without logits readback instrumentation.
        if [ "$mtp" = 0 ]; then extra=(--dump-full-logits "$stem-pipe$pipe.bin"); fi
        CHUNK=$c run_engine "$log" STRATA_DENSE_MMQ=1 \
          STRATA_Q36_SPLIT_MMQ=$mmq STRATA_Q36_PREFILL_PIPE=$pipe -- \
          --tokens "$P" --max-new 64 --mtp "$mtp" "${extra[@]}"
      done
      a=$(grep '^gen:' "$stem-pipe0.log")
      b=$(grep '^gen:' "$stem-pipe1.log")
      test -n "$a" && test "$a" = "$b"
      if [ "$mtp" = 0 ]; then
        test -s "$stem-pipe0.bin"
        cmp "$stem-pipe0.bin" "$stem-pipe1.bin"
      fi
      printf 'PASS chunk=%s split_mmq=%s mtp=%s greedy_equal%s\n' \
        "$c" "$mmq" "$mtp" "$([ "$mtp" = 0 ] && echo ' logits_equal' || true)"
    done
  done
done
echo 'PIPELINE PARITY PASS'
