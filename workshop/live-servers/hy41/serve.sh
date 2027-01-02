#!/bin/bash
# serve.sh PORT CTX [--stock] [..]: promoted hy41-brakefix-v3 (175 W, live prefix cache, max effort default).
set -e; L=$(dirname "$(readlink -f "$0")"); W=/srv/ai/work; X=$W/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S
( cd "$L" && sha256sum -c --quiet live.sha256 ) || { echo "REFUSE: a file of the live engine is missing or has changed" >&2; exit 3; }
for f in $X-00001-of-00002.gguf $X-00002-of-00002.gguf $W/hy41-engram-half/layer1-prefix.bin $W/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors $W/hy41-draft-q8/dfly2.1-q8_0.safetensors $W/hy4.1-flash-unbound-q8-overlay/overlay.bin $W/hy4.1-flash-unbound-q8-overlay/overlay.tsv; do
  [ "$(stat -Lc %s "$f" 2>/dev/null)" = "$(awk -v f="$f" '$2==f{print $1}' "$L/models.size")" ] || { echo "REFUSE: $f is missing or has another size" >&2; exit 4; }; done
[ "$1" != check ] || { echo "OK: engine unchanged, model files present"; exit; }
{ [ -n "$GPUQ_JOB_ID" ] && [ "$GPUQ_CARDS" = 0,1,2 ]; } || { echo "REFUSE: needs all three cards from gpuq, start it with vegajet-hy41" >&2; exit 2; }
free=$(awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$free" -ge 24 ] || { echo "REFUSE: only $free GiB of RAM free, 24 needed" >&2; exit 5; }
for v in $(compgen -e | grep -E '^(VJ_|HY41_|VEGAJET_)' | grep -v '^VJ_GPU_DEVICES$'); do unset "$v"; done
port=$1 ctx=$2; shift 2; export HY41_HEAT=${XDG_RUNTIME_DIR:-/tmp}/vegajet-hy41-heat; trap 'rm -f "$HY41_HEAT" "$HY41_HEAT.new"' EXIT
ras() { cat /sys/bus/pci/devices/0000:{0c,45,48}:00.0/ras/{umc,gfx,sdma,mmhub}_err_count | tr -d ' ' | tr '\n' ','; }; a=$(ras); rc=0; trap : INT TERM
# Aligned thermal rails: Junction 88/78/95 C, HBM 71/64/75 C, VrMem1 Brake=135 / internal guard 131/126/133 (175 W)
VJ_ALLOW_GPU=1 VJ_VA_SLIDE=1 GUARD_JUNCTION=95 GUARD_MEM=75 GUARD_VRMEM=133 python3 -B "$L/guarded.py" python3 -B "$L/hy41_serve.py" --port "$port" --ctx "$ctx" "$@" || rc=$?
if [ "$a" = "$(ras)" ]; then echo "memory errors: none new" >&2; else echo "MEMORY ERROR COUNTERS CHANGED: do not start again, tell the owner. Before: $a after: $(ras)" >&2; exit 9; fi; exit $rc
