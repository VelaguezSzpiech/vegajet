#!/bin/bash
set -euo pipefail
export VJ_ALLOW_GPU=0

P=/srv/dev/projects/m5n-fast
B=/srv/dev-bulk/builds/m5n/fast
R=/srv/dev-bulk/builds/m5n/release
S=/srv/dev-bulk/builds/m5n/fast/agents/sweeps
ROCM=/srv/dev/opt/therock-7.12

mkdir -p "$S/tmp" "$S/co" "$S/logs"
export TMPDIR="$S/tmp"

LOG="$S/logs/hsaco_sweep.log"
: > "$LOG"

{
    echo "=== Standalone CPU-only .hsaco Sweep (M=2..12) ==="
    echo "Kernel source: $S/vj_m5n_once_strip.hip"
    echo "Date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo ""

    for m in 2 3 4 5 6 7 8 9 10 11 12; do
        hs="$S/co/once_m${m}.hsaco"
        co="$S/co/once_m${m}.co"
        isa="$S/co/once_m${m}.isa"
        "$ROCM/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 \
            -I"$P" -I"$P/ops/kernels/m5n" \
            -DM5N_LONG_SWARM -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30 -DONCE_M=$m \
            -x hip "$S/vj_m5n_once_strip.hip" -o "$hs"
        "$ROCM/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle \
            --input="$hs" --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$co"
        "$ROCM/lib/llvm/bin/llvm-objdump" -d --mcpu=gfx906 "$co" > "$isa"

        python3 -B "$P/tools/vj_strict_gate.py" --max-vgpr 40 --no-atomics \
            --src "$S/vj_m5n_once_strip.hip" --kernarg-map "$P/tools/m5n/compact_abi.txt" \
            --gate-bin-dir "$B/joint/dyn1/bin" "$co"
        "$B/joint/dyn1/bin/vj_hsaco_gate" "$co"

        mul_cnt=$(grep -c "v_mul_lo_u32" "$isa" || true)
        if [ "$mul_cnt" -ne 0 ]; then
            echo "FAIL: once_m${m}.co has v_mul_lo_u32=$mul_cnt"
            exit 1
        fi

        python3 - "$m" "$co" "$R/work/ir/tools/iron_rule_compiler_gate.py" "$R/work/ir/specs/hw/3x_mi50_gfx906.json" "$S/tmp" << 'PY'
import json, subprocess, sys, os
m, co, ir, hw, tmp = sys.argv[1:]
m = int(m)
for s in (4, 8):
    k = f"once_strip{s}"
    dyn_lds = 64 * s * m * 4
    prop = os.path.join(tmp, f"ir_m{m}_s{s}.json")
    json.dump({"kernels": [{"name": k, "max_vgpr": 40, "max_flat_load": 0, "max_spills": 0, "dynamic_lds_bytes": dyn_lds}]}, open(prop, "w"))
    r = subprocess.run([sys.executable, "-B", ir, "--hw", hw, "--proposal", prop, "--hsaco", co], capture_output=True, text=True)
    d = json.loads(r.stdout)
    dr = [x for x in d.get("drift_items", []) if x.get("metric") != "verdict"]
    a = d["actual"]
    if "error" in d or dr:
        print(f"IRON FAIL M={m} {k}: error={d.get('error')} drift={dr}")
        sys.exit(1)
    assert a["vgpr_count"] <= 40 and a["vgpr_spill_count"] == 0 and a["sgpr_spill_count"] == 0 and a["scratch_bytes"] == 0
    assert a["flat_load"] == 0 and a["v_mul_lo_u32"] == 0 and a["s_bfe_i64"] == 0
    print(f"IRON PASS M={m} {k}: vgpr={a['vgpr_count']} sgpr={a['sgpr_count']} spill={a['vgpr_spill_count']}/{a['sgpr_spill_count']} flat={a['flat_load']} mul32={a['v_mul_lo_u32']} bfe64={a['s_bfe_i64']} dyn_lds={dyn_lds} max_ds_end={a['max_ds_end']} waves/cu={a['waves_per_cu']}")
PY
    done

    echo ""
    echo "=== Verifying ep (FFN crelu2 + Q8Out epilogue from P/ops/kernels/m5n/vj_m5n_reg.hip) ==="
    "$ROCM/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 \
        -I"$P" -I"$P/ops/kernels/m5n" -DM5N_LONG_SWARM -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30 \
        -DWIDTH=4 -DILP=2 -DL1=0 -x hip "$P/ops/kernels/m5n/vj_m5n_reg.hip" -o "$S/co/reg_ep.hsaco"
    "$ROCM/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle \
        --input="$S/co/reg_ep.hsaco" --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$S/co/reg_ep.co"
    "$ROCM/lib/llvm/bin/llvm-objdump" -d --mcpu=gfx906 "$S/co/reg_ep.co" > "$S/co/reg_ep.isa"
    python3 -B "$P/tools/vj_strict_gate.py" --max-vgpr 40 --no-atomics \
        --src "$P/ops/kernels/m5n/vj_m5n_reg.hip" "$S/co/reg_ep.co"
    python3 - "$S/co/reg_ep.co" "$R/work/ir/tools/iron_rule_compiler_gate.py" "$R/work/ir/specs/hw/3x_mi50_gfx906.json" "$S/tmp" << 'PY'
import json, subprocess, sys, os
co, ir, hw, tmp = sys.argv[1:]
prop = os.path.join(tmp, "ir_ep.json")
json.dump({"kernels": [{"name": "ep", "max_vgpr": 40, "max_flat_load": 0, "max_spills": 0}]}, open(prop, "w"))
r = subprocess.run([sys.executable, "-B", ir, "--hw", hw, "--proposal", prop, "--hsaco", co], capture_output=True, text=True)
d = json.loads(r.stdout)
dr = [x for x in d.get("drift_items", []) if x.get("metric") != "verdict"]
a = d["actual"]
if "error" in d or dr:
    print(f"IRON FAIL ep: error={d.get('error')} drift={dr}")
    sys.exit(1)
print(f"IRON PASS ep: vgpr={a['vgpr_count']} sgpr={a['sgpr_count']} spill={a['vgpr_spill_count']}/{a['sgpr_spill_count']} flat={a['flat_load']} mul32={a['v_mul_lo_u32']} bfe64={a['s_bfe_i64']} waves/cu={a['waves_per_cu']}")
PY

    echo ""
    echo "=== Verifying PROTECTED.sha256 ==="
    sha256sum --quiet -c "$B/PROTECTED.sha256" && echo "PROTECTED_SHA256_OK"
} 2>&1 | tee "$LOG"
