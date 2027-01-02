#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Offline reproduction only. Never invoke the engine or create an install tree.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
: "${VEGAJET_HY41_PIN:?select thermal90}" "${HY41_PROJECT:?select HY41 project}" "${ROCM_PATH:?select ROCm 6.4.1}"
export HIP_PLATFORM=amd PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
unset VJ_HY41_SCREEN_ROWS VJ_HY41_DIRECT VJ_HY41_COPY_INDEX CHECK EMU_CLOCK PYTHONOPTIMIZE
out=${1:?new absolute scratch path}
[[ $out == /* && ! -e $out ]] || exit 2
bash "$here/../apply.sh" D02 "$out"
cd "$out"
export TMPDIR=$PWD
exec > >(tee build.log) 2>&1
set -x
heavy=$HY41_PROJECT/heavy.sh
mkdir stock host
tar xzf source.tgz -C stock
patch --batch --forward --fuzz=0 -o host/hy41_engine.cpp src/tools/hy41_engine.cpp < "$here/opt-in.patch"
patch --batch -R --fuzz=0 -o host/restored.cpp host/hy41_engine.cpp < "$here/opt-in.patch"
cmp src/tools/hy41_engine.cpp host/restored.cpp
"$ROCM_PATH/llvm/bin/clang++" --version
sha256sum "$here"/*.{cpp,py,sh,patch} "$here"/../{apply.sh,prove.sh,extend_screen.py,D02-deep-screen.patch,../patch_heat.py,../heat_frame.hpp} \
    "$ROCM_PATH"/{bin/hipcc,llvm/bin/{clang++,clang-offload-bundler,llvm-objdump,llvm-readelf}} \
    "$HY41_PROJECT"/{heavy.sh,card_gate.py,attn/work/check.py,spf/work/flow.py,gate/math_engine/tools/{gfx906,iron_rule_compiler_gate}.py} > inputs.sha256
"$heavy" bash "$here/compile.sh"
"$heavy" g++ -std=c++20 -O1 -Isrc -Isrc/tools -Isrc/include -I/usr/include/libdrm -DHY41_WITH_PROMPT -c host/hy41_engine.cpp -o host/engine.o
python3 -B "$here/decode.py"
python3 -B "$here/verify.py" | tee gates.log
for label in stock full addon; do
    case $label in
        stock) file=stock-build/vj_hy41_stripe_index.hsaco ;;
        full) file=src-build/vj_hy41_stripe_index.hsaco ;;
        addon) file=vj_hy41_d02.hsaco ;;
    esac
    "$ROCM_PATH/llvm/bin/llvm-readelf" -hSsn "$file" > "$label.elf"
    "$ROCM_PATH/llvm/bin/llvm-objdump" -d "$file" > "$label.isa"
    # The historical register checker may delete its input on refusal: give it only scratch copies.
    cp "$file" "$label.check"
    python3 -B "$HY41_PROJECT/attn/work/check.py" "$label.check" "$label.isa" | sort -u > "$label.registers"
    ! grep -q REFUSED "$label.registers" || exit 1
    test "$(grep -c ' ok$' "$label.registers")" = "$(grep -c '^    \.name:' "$label.elf")"
done
(cd src
 python3 -B tools/hy41_hazard_check.py ../vj_hy41_d02.hsaco:vj_hy41_far_screen_rows
 python3 -B "$HY41_PROJECT/spf/work/flow.py" ../vj_hy41_d02.hsaco vj_hy41_far_refine vj_hy41_far_screen_rows
 for t in stock src; do python3 -B "$HY41_PROJECT/spf/work/flow.py" "../$t-build/vj_hy41_stripe_index.hsaco" vj_hy41_stripe_scan; done
) | tee hazards.log
proof=$HY41_PROJECT/sprint-1227b/patches/F-03-screen-proof.patch
echo "8b5feb490efc46db4e5755add46a142cbb122b8f9937dd48ea7983cb460582e8  $proof" | sha256sum -c -
mkdir historical
(cd historical; patch --batch --forward --fuzz=0 -p1 < "$proof"; cd proofs/hy41-deep-screen
 for f in p.json proof.json; do cmp "$f" "$HY41_PROJECT/spf/src/proofs/hy41-deep-screen/$f"; done
 "$HY41_PROJECT/gate/math_engine/iron-rule" prove --hw 3x_mi50_gfx906 --model hy41_iq3s_tp3 --proposal p.json > receipt.json)
python3 -B "$HY41_PROJECT/card_gate.py" spf hy41-deep-screen | tee historical/card_gate.log
"$heavy" bash "$here/../prove.sh" "$PWD"
"$heavy" python3 -B "$here/control.py" |& tee control.log
sha256sum -c inputs.sha256
sha256sum *-build/{*.hsaco,module_gate,control.cpp} vj_hy41_d02.hsaco addon.hip{,h} *.isa *.elf *.json *.cells *.registers host/{engine.o,hy41_engine.cpp} proofs/proof.log historical/proofs/hy41-deep-screen/*.json > outputs.sha256
sha256sum -c --quiet outputs.sha256
echo 'PASS CPU/static add-on only; neither hardware nor promotion clearance'
