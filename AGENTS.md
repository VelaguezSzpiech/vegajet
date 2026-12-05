# AGENTS.md — ULTRA-FAST PARALLEL EXECUTION CONTRACT (`feat/universal-engine`)

1. **NO QUESTIONS. NO SKELETON COMMITS.** Never stop to ask questions, confirm plans, or pause between commits. Never commit launch plans with "missing ops" or metadata-only shells—every commit must implement, link, and unit-test a complete vertical slice.
2. **TWO-TIER PIPELINE (KILL 850-TEST INNER-LOOP CHURN):**
   - **Inner Loop (<15s):** Build with `-j$(nproc)` and run ONLY the single touched test target (`cmake --build <dir> --target <test_target> -j$(nproc) && ./<dir>/tests/<test_target>`) plus CMake's automated `.hsaco` ISA gate (`$VEGAJET_ROCM_PATH/bin/hipcc --genco --offload-arch=gfx906 -O3 -mllvm -disable-machine-licm` + `llvm-objdump-18`) when `.hip` changes. NEVER run `Release` + `-O3 -Werror` + `ASan/UBSan` matrices mid-slice, and NEVER compile `.hip` by hand.
   - **Outer Gate (STRICTLY ONCE per commit):** Full 3-build `ctest` matrix + `tools/privacy_audit.sh` (`rc=0`).
3. **PARALLEL DISJOINT EXECUTION:**
   - Fan out independent file groups in parallel across verified fast-mode workers (`Sol` / `Terra` / `Luna`, strictly disjoint files) or execute in parallel batches. NEVER route to broken `opencode-go/deepseek-v4.1-flash` or `mistral-vibe`.
4. **2-TRY HARD LIMIT & DEAD ENDS:**
   - If a kernel fails `0 B` SGPR/VGPR spill, `<=48` VGPR (stream) / `<=64` VGPR (super), `<24,576 B .text`, or `lds_dword == 0` twice, split/refactor immediately.
   - **Dead Ends (Never Re-Test):** Monolithic all-layer megakernels, odd-256B row padding on clean 128-bit strides, blanket `glc=1 slc=1` on MoE sub-fields, silent lossy downward requants when lossless `VJ_IQ_PACKED` fits, pure INT4-query KV attention, `SOLVE_TRI` CPU fallback, `mlock()` on multi-GB host tables.
5. **HARD ISOLATION:** Strictly 100% CPU-only (`0 /dev/kfd`, `0 gpuq`) while `feat/qwen4exp-native` owns the cards; zero edits to `ops/kernels/vj_qwen4exp.hip`, `ops/qwen4exp_launch.hpp`, or `models/qwen4exp/*`.
