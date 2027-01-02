#!/bin/bash
# serve.sh PORT CTX: the live DeepSeek web server (engine 08c4a71e). Started by ~/.local/bin/vegajet-ds41 through gpuq + guarded.py; "serve.sh check CTX" opens no card.
set -e; L=$(dirname "$(readlink -f "$0")"); C=$2; P=$MNT/ai-active/models/deepseek/v4.1-flash-1214-giga-fitq
( cd $L && sha256sum -c --quiet live.sha256 ) || { echo "REFUSE: a file of the live engine has changed"; exit 3; }
if [ "$1" != check ]; then
  { [ -n "$GPUQ_JOB_ID" ] && [ "$GPUQ_CARDS" = 0,1,2 ]; } || { echo "REFUSE: needs the exclusive gpuq lease"; exit 2; }
  [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 41 ] || { echo "REFUSE: needs 41 GiB of free memory"; exit 77; }
fi
for v in $(compgen -e | grep -E '^(VJ_|VEGAJET_)' | grep -v '^VJ_GPU_DEVICES$'); do unset $v; done
. $L/switches.sh; export VEGAJET_CTX=$C; mkdir -p -m 700 $VJ_PREFIX_CACHE_DIR
A=(serve $P --gpu 0,1,2 --tp 3 --slots 1 --ctx $C --hsaco-dir $L/hsaco --host 127.0.0.1 --model-id ds41 --max-body-mib 64 --enable-thinking --reasoning-format auto)
[ "$1" = check ] && { python3 $L/check_sums.py $L/hsaco; $L/vegajet bench $P --tp 3 --ctx $C --arena-gib 30.2 -n 1 --hsaco-dir $L/hsaco --dry-run 2>&1 | grep 'dry-run:\|raw plan:'; exec $L/vegajet "${A[@]}" --dry-run; }
exec $L/vegajet "${A[@]}" --port $1
