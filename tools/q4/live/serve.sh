#!/bin/bash
# serve.sh PORT CHATS CTX EFFORT [server flags]: the live Qwen4 server (uncensored ablit).
# Started by vegajet-qwen4 through gpuq. "serve.sh check" and "check-model" open no card.
set -e; L=$(dirname "$(readlink -f "$0")")
M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
G=$M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf
P=$M/Qwen4-35B-A3B-engram-Q8_0.gguf_file
( cd "$L" && sha256sum -c --quiet live.sha256 ) || { echo "REFUSE: a file of the live engine is missing or has changed" >&2; exit 3; }
[ "$(stat -Lc %s "$G" 2>/dev/null)" = 24719106144 ] && [ "$(stat -Lc %s "$P" 2>/dev/null)" = 21760487616 ] || { echo "REFUSE: a model file in $M is missing or has another size" >&2; exit 4; }
case $1 in
  check) echo "OK: engine unchanged, model files present"; exit;;
  check-model) (cd $M && sha256sum -c SHA256SUMS); exit;;
esac
{ [ -n "$GPUQ_JOB_ID" ] && [ "$GPUQ_CARDS" = 0,1,2 ]; } || { echo "REFUSE: needs all three cards from gpuq, start it with vegajet-qwen4" >&2; exit 2; }
# No switch of an experiment may reach the live server.
for v in $(compgen -e | grep -E '^(VJ_|VEGAJET_)' | grep -v '^VJ_GPU_DEVICES$'); do unset "$v"; done
export VJ_Q4_PREFILL_CHUNK=128
exec "$L/vj_q4_serve" --kdir "$L" --gguf "$G" --ple-gguf "$P" --mode ablit --port "$1" --chats "$2" --max-seq "$3" --effort "$4" "${@:5}"
