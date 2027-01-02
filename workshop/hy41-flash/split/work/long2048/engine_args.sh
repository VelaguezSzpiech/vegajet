# engine_args.sh: arguments of one prefill job for lane split long2048.
STATE=${STATE:-/srv/dev-projects/none}; DEC=${DEC:-/srv/dev-projects/none}; BUDGET=${BUDGET:-100000}
engine_args() {
  local M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S
  A=(--model $M-00001-of-00002.gguf --table $M-00002-of-00002.gguf --mod /srv/dev-bulk/builds/hy41/split/long2048_eng/mod --context ${CTX:-2048} --batch $1 --decode-after ${DA:-1})
  [ $1 -le 32 ] || A+=(--allow-large-batch)
  case $2 in
  read) A+=(--decode-after ${DA:-8}); for x in ${PROMPTS:-1920}; do A+=(--case p$x:${PROMPTDIR:-/srv/dev-projects/none}/p$x.i32); done;;
  drylong) A+=(--decode-after ${DA:-8}); for x in ${PROMPTS:-2112}; do A+=(--case p$x:${PROMPTDIR:-/srv/dev-projects/none}/p$x.i32); done;;
  *) return 2;;
  esac
  A+=("${@:3}")
  [ "$2" = read ] || A+=(${TRIAL---trial})
}
