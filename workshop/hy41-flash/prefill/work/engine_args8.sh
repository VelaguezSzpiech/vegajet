# engine_args8.sh: arguments of one whole-model prefill job, the same for dry run, replay and cards. engine_args ROWS exact|speed OUTDIR [--split|--even|--both|--with-even]
engine_args() {
  local G=/srv/dev/projects/hy41-flash/ref/work/golden M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S c
  A=(--model $M-00001-of-00002.gguf --table $M-00002-of-00002.gguf --mod /srv/dev-bulk/builds/hy41/prefill/engine_v8/mod --context 2048 --batch $1 --decode-after 1)
  [ $1 -le 32 ] || A+=(--allow-large-batch)
  case $2 in
  exact) case $1 in 32) c=(--one-step --case en:$G/en.i32:0,1,16,30,31);; 64) c=(--one-step --case de:$G/de.i32:0,1,16,37,38);; 128) c=(--case tool:$G/tool.i32:0,1,16,219,220);; *) return 2;; esac
    A+=(--against 1024 --all-logits "${c[@]}" --out $3);;
  speed) A+=(--repeat 3 --profile --case long:/srv/dev/projects/hy41-flash/pq2/work/long1920.i32);;
  *) return 2;; esac
  [ -z "${4:-}" ] || A+=("$4")
}
