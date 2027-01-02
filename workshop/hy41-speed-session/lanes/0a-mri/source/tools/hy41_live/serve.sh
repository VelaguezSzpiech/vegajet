#!/bin/bash
# serve.sh PORT CTX [--stock] [..]: the live Hy4.1 Flash server. Started by vegajet-hy41 through gpuq. "serve.sh check" opens no card.
set -e; L=$(dirname "$(readlink -f "$0")"); W=/srv/ai/work; X=$W/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S
( cd "$L" && sha256sum -c --quiet live.sha256 ) || { echo "REFUSE: a file of the live engine is missing or has changed" >&2; exit 3; }
for f in $X-00001-of-00002.gguf $X-00002-of-00002.gguf $W/hy41-engram-half/layer1-prefix.bin $W/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors $W/hy41-draft-q8/dfly2.1-q8_0.safetensors $W/hy4.1-flash-unbound-q8-overlay/overlay.bin $W/hy4.1-flash-unbound-q8-overlay/overlay.tsv; do
  [ "$(stat -Lc %s "$f" 2>/dev/null)" = "$(awk -v f="$f" '$2==f{print $1}' "$L/models.size")" ] || { echo "REFUSE: $f is missing or has another size" >&2; exit 4; }; done
[ "$1" != check ] || { echo "OK: engine unchanged, model files present"; exit; }
{ [ -n "$GPUQ_JOB_ID" ] && [ "$GPUQ_CARDS" = 0,1,2 ]; } || { echo "REFUSE: needs all three cards from gpuq, start it with vegajet-hy41" >&2; exit 2; }
free=$(awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$free" -ge 24 ] || { echo "REFUSE: only $free GiB of RAM free, 24 needed" >&2; exit 5; }
for v in $(compgen -e | grep -E '^(VJ_|HY41_|VEGAJET_)' | grep -v '^VJ_GPU_DEVICES$'); do unset "$v"; done      # no switch of an experiment may reach the live server
port=$1 ctx=$2; shift 2; export HY41_HEAT=${XDG_RUNTIME_DIR:-/tmp}/vegajet-hy41-heat; trap 'rm -f "$HY41_HEAT" "$HY41_HEAT.new"' EXIT; ras() { cat /sys/bus/pci/devices/0000:{0c,45,48}:00.0/ras/{umc,gfx,sdma,mmhub}_err_count | tr -d ' ' | tr '\n' ','; }; a=$(ras); rc=0; trap : INT TERM      # the programs below get the signal themselves; the memory error counters are still compared afterwards
# heat: the engine slows down from 75 C junction or 68 C memory and uses shared thermal limits at 88 or 71; the guard ends it at 90 or 72
VJ_ALLOW_GPU=1 VJ_VA_SLIDE=1 GUARD_JUNCTION=90 GUARD_MEM=72 python3 -B "$L/guarded.py" python3 -B "$L/hy41_serve.py" --port "$port" --ctx "$ctx" "$@" || rc=$?
if [ "$a" = "$(ras)" ]; then echo "memory errors: none new" >&2; else echo "MEMORY ERROR COUNTERS CHANGED: do not start again, tell the owner. Before: $a after: $(ras)" >&2; exit 9; fi; exit $rc
