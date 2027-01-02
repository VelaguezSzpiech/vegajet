#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# CPU-only. Invoke once per fresh directory through the campaign heavy.sh.
# No context, queue, model mapping or accelerator API is opened here.
set -euo pipefail
umask 077
ulimit -c 0
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
root=$(realpath "$DEV_BULK/builds/hy41/cert-1229-1229")
log="$root/raw/boot1511"
out=$(realpath -m "${1:?new proof directory}")
[[ "$(dirname "$out")" == "$log" && ! -e "$out" && "$(basename "$out")" == r02-proof-* ]]
src="$log/source-v3-baseline/source"
stock="$root/raw6g/build/engines/hy41/pmod/vj_hy41_prefill_expert.hsaco"
gate="$log/r02-cpu-tools"
original=/opt/rocm-6.4.1
rock=/srv/dev/opt/therock-7.12
mkdir -m 700 "$out"
export TMPDIR="$out" LC_ALL=C PYTHONDONTWRITEBYTECODE=1
cd "$src"
sha256sum --quiet -c ../staged.sha256
sha256sum --quiet -c ../inputs.sha256
cat > "$out/reference.sha256" <<PINS
f1d87faa6d8bb545b7e8a584e81e980a515a4807d9acd036d959fb4243a27b8d  $stock
d3bc2787c5f78a96b2b2a8836aed1a8623fb219a645bb032776de3676efc4773  ops/kernels/vj_hy41_prefill_expert.hip
c73ca514d787b9bcf9ef64911a49d32e7bc5cd636d97637ec918bd53225304f0  ops/kernels/vj_hy41_prefill_common.hiph
9d892fc5786b0f8ea0c8abd685e524775d246fd2f553dc379b3900a60393f2f0  ops/kernels/vj_hy41_prefill_moe.hip
5118dfb08ee1c0c0c77aa72d6f96729642f57fcfa645463439e27fc945a69769  ops/kernels/vj_hy41_prefill_rows128.hip
1c4274e467788c48e7a488fa76588115b333f2d63c49184bad6377cf3336d15a  core/hy41_layout.hpp
91caef55060f5ea4d9fa4ce908c3b079faa44e588256c3259291cf99f31e986a  core/hy41_prefill.hpp
9d05ea1999bfae1dc5eb53b4c00748aed1574183f99eac1d53db7167dc933748  core/kfd_device.hpp
cad25b7be03309dfcc2e7531f71977baedfbb270175840f0bf21bdf07bd85ba5  tests/hy41_emu/hip/hip_runtime.h
a9ced5d5da0ce9be3a89187b04e0eed325a39104c6d496b9e0a3362ee5c6b0c2  tools/hy41_fp_check.py
235053168d52cc1426aa8ee004dc638e9698c06a3e6c5ade8165178c4692aaa1  $repo/tools/vj_strict_gate.py
1cc07063ee5fd8d01f421c6f29c4373f072e9ccf9163a032b319cb7b09650d4d  $gate/vj_isa_scan
02985062207cb7816858cabf6fa9ecf4ee9dc17d8c0a683fcc75ee8f3c184473  $gate/vj_hsaco_gate
PINS
sha256sum --quiet -c "$out/reference.sha256"
sha256sum "$here"/{install.hpp,module.hip,paired.hiph,test_pair.cpp,test_plan.cpp,prove.sh,native.py,object_audit.py} > "$out/source.sha256"
export HIP_PLATFORM=amd HCC_AMDGPU_TARGET=gfx906 VJ_THEROCK="$original"
for version in original rock; do
    if [[ "$version" == rock ]]; then
        export ROCM_PATH="$rock"
        expected=a73ba2e861ec9d774d1eb39d513094656f60e8ea7d78da2c091059120cbdfd69
    else
        export ROCM_PATH="$original"
        expected=98d91e58efc5bbb17eab28f3ea2744e1a73292d064302e46a764148f790b98ad
    fi
    dir="$out/$version"
    mkdir "$dir"
    "$ROCM_PATH/bin/hipcc" --genco --offload-arch=gfx906 -O3 -ffp-contract=fast -fuse-cuid=none \
        -std=c++20 -I. -x hip "$here/module.hip" -o "$dir/paired.bundle"
    "$ROCM_PATH/llvm/bin/clang-offload-bundler" --type=o --unbundle \
        --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input="$dir/paired.bundle" --output="$dir/paired.hsaco"
    echo "$expected  $dir/paired.hsaco" | sha256sum -c -
    "$original/llvm/bin/llvm-readelf" --notes --symbols --program-headers "$dir/paired.hsaco" > "$dir/elf"
    for direction in up down; do
        name="vj_hy41_pre_${direction}_iq4xs_v7_t2"
        python3 -B tools/hy41_fp_check.py "$dir/paired.hsaco:$name" "$stock:$name"
    done
    check=(python3 -B "$repo/tools/vj_strict_gate.py" --gate-bin-dir "$gate"
           --src "$here/paired.hiph" --no-barriers-or-atomics)
    "${check[@]}" "$dir/paired.hsaco" | tee "$dir/gate.log"
    "${check[@]}" --audit --require-audit-pass "$dir/paired.hsaco" | tee "$dir/audit.log"
    [[ "$(grep -c ' PASS$' "$dir/audit.log")" == 2 ]]
done
python3 -B "$here/object_audit.py" "$stock" "$out/rock/paired.hsaco" | tee "$out/object.json"
for test in pair plan; do
    for mode in fast san; do
        flags=(-O2)
        if [[ "$mode" == san ]]; then
            flags=(-O1 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
        fi
        artifact="$out/$test-$mode"
        clang++ -std=c++20 "${flags[@]}" -ffp-contract=on -mfma -Itests/hy41_emu -I. -I"$here" \
            "$here/test_$test.cpp" -o "$artifact"
        "$artifact" | tee "$artifact.log"
    done
    cmp "$out/$test-fast.log" "$out/$test-san.log"
done
sha256sum --quiet -c "$out/reference.sha256"
sha256sum --quiet -c "$out/source.sha256"
cd "$out"
sha256sum source.sha256 reference.sha256 object.json {plan,pair}-{fast,san}{,.log} \
    {rock,original}/{paired.hsaco,audit.log,gate.log} > output.sha256
sha256sum --quiet -c output.sha256
echo 'PASS offline-only, no native device work'
