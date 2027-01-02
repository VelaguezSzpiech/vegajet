#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
export VJ_ALLOW_GPU=0
cd "$(dirname "$0")"
repo=../repo
llvm=/srv/dev/opt/therock-7.12/lib/llvm/bin
notes=$llvm/llvm-readelf
[[ -x "$notes" ]] || notes=/opt/rocm/llvm/bin/llvm-readelf
python3 generate.py
git -C "$repo" apply --check ../w64_sol_wob_mega/candidate_B.vm_engine.patch

for c in A B; do
    flock ../compile_0.lock ../fast_lab/compile_hsaco.sh "$PWD/candidate_$c.hip" \
        "$PWD/candidate_$c.hsaco" --max-vgpr 40 --kernarg-map kernarg.map 2>&1 | tee "$c.log"
    awk '$1 == "vj_ds41_raw_wob_mega" && $10 ~ /^PASS/ && $2 <= 40 && $5 == 0 && $6 <= 16384 && $7 == 0 && $8 == 0 && $9 == 0 {ok=1} END{exit !ok}' "$c.log"
    "$llvm/llvm-objdump" -d --mcpu=gfx906 "candidate_$c.hsaco" > "$c.isa"
    readelf -SW "candidate_$c.hsaco" > "$c.sections"
    "$notes" --notes "candidate_$c.hsaco" > "$c.notes"
    section_size=$(awk '$3==".text" {print $7}' "$c.sections")
    [[ "$section_size" && $((16#$section_size)) -le 16384 ]]
    printf '%s ELF .text: %d bytes\n' "$c" "$((16#$section_size))"
    mkdir -p "$c"
    cp "candidate_$c.hsaco" "$c/vj_ds41_raw_wob_mega.hsaco"
    python3 "$repo/tools/hsaco_manifest.py" --root "$c"
    python3 "$repo/tools/hsaco_manifest.py" --root "$c" --verify --strict-extra
done

flags=(-std=c++20 -O2 -ffp-contract=off -ffunction-sections -fdata-sections -I"$repo" -I"$repo/include" -I"$repo/ops/kernels")
nice -n 15 g++ "${flags[@]}" "$repo/tests/test_ds41_raw_wob_ar_overlap_cpu.cpp" "$repo/core/vm_lower_ds41.cpp" -Wl,--gc-sections -o reference_oracle
nice -n 15 g++ "${flags[@]}" oracle.cpp "$repo/core/vm_lower_ds41.cpp" -Wl,--gc-sections -o candidate_oracle
{
    ./reference_oracle
    ./candidate_oracle
    for expected in '--corrupt-wire:ref.rx==a.rx&&ref.rx==b.rx' '--mask-xor:!std::memcmp(u,z,sizeof(u))'; do
        arg=${expected%%:*}
        rc=0
        msg=$(./candidate_oracle "$arg" 2>&1) || rc=$?
        [[ "$rc" == 1 && "$msg" == "oracle mismatch: ${expected#*:}" ]]
        printf 'negative control %s rejected (rc=%s): %s\n' "$arg" "$rc" "$msg"
    done
} | tee oracle.log
(cd "$repo" && bash tools/privacy_audit.sh) | tee privacy.log
