# engine_args.sh: the arguments of one whole-prefill job; used by replay.sh (CPU) and run_engine.sh (cards). engine_args BATCH ARM OUTDIR
G=/srv/dev/projects/hy41-flash/ref/work/golden; M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S
engine_args() {   # tool: all logits and values of some positions, then one decode step on the same caches; long: 1920 tokens three times, the third with time stamps
  local arm=(); case $2 in whole) ;; both) arm=(--both);; split) arm=(--split);; rows2) arm=(--split --two-rows);; *) echo "arm both, whole, split or rows2" >&2; return 2;; esac
  [[ $1 =~ ^(32|64|96|128)$ ]] || { echo "rows 32, 64, 96 or 128" >&2; return 2; }
  A=(--model $M-00001-of-00002.gguf --table $M-00002-of-00002.gguf --mod /srv/dev-bulk/builds/hy41/pq2/engine/mod --context 2048 --batch $1 --allow-large-batch --decode-after 1 --repeat 3 --profile --out $3 "${arm[@]}"
     --case tool:$G/tool.i32:0,1,16,95,219,220 --case long:/srv/dev/projects/hy41-flash/pq2/work/long1920.i32)
}
