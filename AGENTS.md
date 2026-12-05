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

6. **PROVEN DEAD ENDS AND SAFETY RULES (ported from `feat/qwen4exp-native` `AGENTS.md` / `2ac5d80`, measured on this rig; do not re-test without new evidence):**
   - **No multi-WG `gdn_split`** (GDN recurrence over rows, 8 WGs per head, state in VGPRs): two tries; output differed from the one-WG-per-head kernel from token 0, MTP K=1 slower (110.5 vs 116.1 tok/s).
   - **No register-resident GDN step kernel:** tried and reverted in `2ac5d80` (ISA gate spills). GDN verify uses the single-write + recompute-on-reject *semantics* (`core/gdn_tree_verify` `gdn_single_write_*`, bit-exact vs chronological FP32); a GPU kernel for it must pass the ISA gate first, two strikes.
   - **No odd-256 B row padding** on clean 128-bit strides (6-9 % slower).
   - **No blanket `glc=1 slc=1`** on shared / multi-hit MoE weights (+10 ms): `glc=0 slc=0` on shared and >= 2-hit experts, streaming only on 1-hit decode experts (`core/verify_cache_policy`, tested).
   - **EVICT is opt-in** (`RuntimeConfig::evict` budget 0 by default, tested) until a live GPU `--sweep` proves a net win on the target model (measured neutral to -14 % at m <= 4 verify rows on Qwen4).
   - **No per-32 sub-block `Q4_K` / `Q5_K` slice repacking** (f16 d/dmin + 6-bit scales inflate 0.69 -> 1.06 B/weight).
   - **XOR / `k_start` channel stagger of weight planes** measured -6..-9 % on the qwen4exp GEMVs. The universal `GemvQ3Dot8` / `GemvQ2Dot8` carry a `k_start` stagger from Slice 3B: unmeasured on this engine, A/B it in the first GPU `--sweep` window and drop it on a loss.
   - Also dead on qwen4exp: 2 rows per wave on <= 48-VGPR standalone GEMVs (-10.3 %), WG0-only router top-k, record/replay step interpreters over an unfused dispatch list, `amdgpu.vm_block_size=11`.
   - **Queue memory:** AQL rings, rptr/wptr/signal pages and the kernarg ring are kernel-owned **GTT BOs only** (USERPTR caused CPF page faults at process start; the universal engine refuses `VEGAJET_QUEUE_USERPTR`).
   - **Thermal / stop rules:** HBM (TMem) soft ceiling 75 C, 80 C hard kill; sweep runs back to back with **0 s cooldowns**; a 100 ms clock / power / temperature logger on the card that has shown clock pins. A clock pin under load, any UE / DE > 0, a GPU VM fault or TMem >= 75 C halts GPU work and keeps the guard latch set; clearing it is the owner's call.
