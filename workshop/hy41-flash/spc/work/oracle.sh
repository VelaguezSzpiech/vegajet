#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/spc/src
B=/srv/dev-bulk/builds/hy41/s1227b/spc
export TMPDIR=$B/tmp
D=$B/$1; mkdir -p "$D"
if [ "$1" = ref ]; then git show 8c872fe2:ops/kernels/vj_hy41_pre_far.hip > "$D/kernel.hip"; else cp ops/kernels/vj_hy41_pre_far.hip "$D/kernel.hip"; fi
python3 -B - "$D" <<'PY'
import sys,pathlib
s=pathlib.Path('tests/test_hy41_pre_far.cpp').read_text().replace('ops/kernels/vj_hy41_pre_far.hip','kernel.hip')
s=s.replace('        for (uint32_t m = 0; m < 61;', '''        fwrite(lat.data(), sizeof(float), lat.size(), trace);
        for (uint32_t m = 0; m < 61;''').replace('        const auto old = cand[c];','        fwrite(cand[c].data(), sizeof(float), cand[c].size(), trace); const auto old = cand[c];')
s=s.replace('int main(', 'FILE* trace = fopen("bits.bin", "wb");\nint main(')
assert 'trace = fopen' in s and 'fwrite(lat' in s
pathlib.Path(sys.argv[1]+'/oracle.cpp').write_text(s)
PY
../../heavy.sh clang++ -std=c++20 -O2 -march=native -ffp-contract=off -fno-stack-protector -DHY41_EMU -Itests/hy41_hip_emu -I. -o $D/emu $D/oracle.cpp -pthread -Wno-everything
cd "$D"
timeout 240 nice ./emu
sha256sum bits.bin
if [ "$1" != ref ]; then cmp bits.bin ../ref/bits.bin; fi
