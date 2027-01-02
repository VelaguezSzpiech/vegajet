# engine_args26.sh: arguments of one whole-model prefill job, the same for dry run, replay and cards. engine_args ROWS code|de|tool|code+tool|pair|speed OUTDIR [--split|--even|--both|--with-even]
STATE=${STATE:-/srv/dev/projects/hy41-flash/prefill/state20}; DEC=${DEC:-/srv/dev/projects/hy41-flash/prefill/decodings}; BUDGET=${BUDGET:-58}     # replays set both: their zeros must never reach the kept decodings of the cards
engine_args() {
  local G=/srv/dev/projects/hy41-flash/ref/work/golden M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S c
  A=(--model $M-00001-of-00002.gguf --table $M-00002-of-00002.gguf --mod /srv/dev-bulk/builds/hy41/plain/engine_v21t/mod --context 2048 --batch $1 --decode-after 1)
  [ $1 -le 32 ] || A+=(--allow-large-batch)
  case $2 in
  code) A+=(--against 1024 --all-logits --case code:$G/code.i32:0,1,16,31,32 --out $3 --state $STATE --decodings $DEC --budget $BUDGET);;       # 33 tokens
  de) A+=(--against 1024 --all-logits --case de:$G/de.i32:0,1,16,37,38 --out $3 --state $STATE --decodings $DEC --budget $BUDGET);;     # 38 tokens, then planted errors: three must be caught, four sizes only measure
  code+tool) A+=(--against 1024 --all-logits --case code:$G/code.i32:0,1,16,31,32 --case tool:/srv/dev/projects/hy41-flash/prefill/work/tool130.i32:0,1,16,128,129 --out $3 --state $STATE --decodings $DEC --budget $BUDGET);;     # one load
  tool) A+=(--against 1024 --all-logits --case tool:/srv/dev/projects/hy41-flash/prefill/work/tool130.i32:0,1,16,128,129 --out $3 --state $STATE --decodings $DEC --budget $BUDGET);;     # first 130 tokens, several batches
  yard[1-4]) A+=(--against 1024 --all-logits --case $2:/srv/dev/projects/hy41-flash/prefill/src-v20/tests/data/hy41_yardstick/$2.i32:0,1,16,128,129 --out $3 --state $STATE --decodings $DEC --budget $BUDGET);;     # the four fixed texts of the yardstick
  pair) [ $1 != 64 ] || c=(--case de:$G/de.i32:0,1,16,37,38); [ $1 = 64 ] || c=(--case tool:/srv/dev/projects/hy41-flash/prefill/work/tool130.i32:0,1,16,128,129)    # exact first, then speed in turns, one load
    A+=(--against 1024 --all-logits "${c[@]}" --out $3 --state $STATE --decodings $DEC --budget $BUDGET --repeat 3 --profile --case long:/srv/dev/projects/hy41-flash/pq2/work/long1920.i32);;
  arms) A+=(--repeat 2 --pause ${PAUSE:-1} --budget $BUDGET --case long:$([ ${ARMTOK:-384} = 1920 ] && echo /srv/dev/projects/hy41-flash/pq2/work/long1920.i32 || echo /srv/dev/projects/hy41-flash/prefill/work/long384.i32));;     # speed passes only, in turns; the caller adds --arms or --arms-without-split
  ends) A+=(--ends ${ENDS:-0,1,2,3,31,33,62,63} --decode-after ${ENDTOK:-8} --pause ${PAUSE:-12} --case end:$([ -n "${ENDFILE:-}" ] && echo $ENDFILE && exit; [ ${ARMTOK:-1920} = 1920 ] && echo /srv/dev/projects/hy41-flash/pq2/work/long1920.i32 || echo /srv/dev/projects/hy41-flash/prefill/work/long384.i32));;     # 0: whole text; exact64 against the default way
  read) A+=(--decode-after 8); for x in ${PROMPTS:-1920}; do A+=(--case p$x:${PROMPTDIR:-/srv/dev/projects/hy41-flash/plain/work/v21/prompts}/p$x.i32); done;;     # the release as it is used: no trial switch
  speed) A+=(--repeat 3 --profile --case long:/srv/dev/projects/hy41-flash/pq2/work/long1920.i32);;
  *) return 2;; esac
  [ $2 != de ] || { [ -n "${4:-}" ] && [[ ! $4 =~ ^--(values|all64|dense|latents|products|full64)$ ]]; } || [ "${5:-}" = --second-set ] || A+=(--plant)      # a second set has --second-set as fourth argument: no planted errors there
  [ -z "${EXPECT:-}" ] || A=(--expect "$EXPECT" "${A[@]}")
  A+=("${@:4}"); [ $2 = read ] || A+=(${TRIAL---trial})      # everything but "read" is a trial; TRIAL= for older engines
}
