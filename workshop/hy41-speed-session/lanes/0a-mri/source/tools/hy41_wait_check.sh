#!/bin/bash
# CPU only. Usage: ../../light.sh tools/hy41_wait_check.sh OUT ARM [ARM ...]
set -euo pipefail
D=$(realpath "$1"); shift
cd "$(dirname "$0")/.."
export TMPDIR="$D"
g++ -std=c++20 -O1 -I. tests/test_hy41_synth_wait.cpp "$D/obj/gguf_reader.o" -o "$D/waits"
python3 -B tools/hy41_wait_resources.py "$D/mod" > "$D/limits"
"$D/waits" "$@" < "$D/limits"
modules=(vj_hy41_step site site4 prefolded)
for arm in "$@"; do
    if [[ +$arm+ == *+stack+* ]]; then modules+=(vj_hy41_stack_push2); break; fi
done
for m in "${modules[@]}"; do
    obj="$D/mod/$m.hsaco"
    # The per-cell check must not have been optimized into an unlimited spin.
    llvm-objdump -d "$obj" > "$D/$m.wait.isa"
    clocks=$(grep -c s_memrealtime "$D/$m.wait.isa")
    bounds=$(grep -cE '0x4c4b4[01]' "$D/$m.wait.isa")
    min=2; if [[ $m == vj_hy41_step || $m == vj_hy41_stack_push2 ]]; then min=1; fi
    (( clocks>=2*min && bounds>=min )) || exit 1
    echo "ISA $m clocks=$clocks deadline_literals=$bounds ticks=5000000 PASS"
done
sha256sum "$D/hy41_synth" "$D/mod/SHA256SUMS"
