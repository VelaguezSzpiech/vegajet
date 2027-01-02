#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
base=/srv/dev-bulk/builds/hy41/cert-1229-1229/slots/serve/tag-host-a1/build
mkdir -p cpu build
export TMPDIR="$root/build"
cd source
args=(-std=c++20 -O1 -I. -I"$base/cmake/generated" -Iinclude -I/usr/include/libdrm -DHY41_WITH_PROMPT)
case ${1:-all} in
engine)
    g++ "${args[@]}" -c tools/hy41_engine.cpp -o ../build/engine.o
    g++ -o ../build/hy41_flash.new ../build/engine.o "$base"/obj/{prompt,hsaco_gate,grid_planner,gguf_reader,kfd_runtime,hsaco_bundle,gpu_select,host_preflight,vram_planner}.o -lpthread -ldl
    chmod 0400 ../build/hy41_flash.new
    mv -f ../build/hy41_flash.new ../build/hy41_flash
    sha256sum ../build/{engine.o,hy41_flash} ;;
cpu)
    dest=$(mktemp -d ../cpu/gen.XXXXXX)
    python3 -B /srv/dev/projects/vj-hy41-cert-1229/tools/hy41/slots/cpu_bounded.py . "$dest"
    python3 -B - "$dest/cpu_room.cpp" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1]); s=p.read_text(); assert s.count('slots::expected_taken(c)')==1
p.write_text(s.replace('slots::expected_taken(c)','raw_taken(c)'))
PY
    mv "$dest"/cpu_* ../cpu/; rmdir "$dest"
    for unit in ../cpu/{cpu_room,cpu_prompt}.cpp core/gguf_reader.cpp /srv/dev/projects/hy41-flash/draft/work/standin/fake_kfd.cpp; do
        g++ "${args[@]}" -DVJ_CPU_STANDIN -ffunction-sections -fdata-sections -c "$unit" -o "../cpu/$(basename "$unit" .cpp).o"
    done
    g++ ../cpu/{cpu_room,cpu_prompt,gguf_reader,fake_kfd}.o -Wl,--gc-sections -lpthread -o ../cpu/room ;;
calc)
    g++ "${args[@]}" -DVJ_CPU_STANDIN -ffunction-sections -fdata-sections ../calc_admission.cpp ../cpu/{cpu_prompt,gguf_reader}.o -Wl,--gc-sections -lpthread -o ../calc_admission ;;
host)
    g++ "${args[@]}" -ffunction-sections -fdata-sections ../host_test.cpp -Wl,--gc-sections -lpthread -o ../cpu/host_test ;;
all) cd ..; for target in engine cpu calc host; do bash build.sh "$target"; done ;;
*) exit 2 ;;
esac
