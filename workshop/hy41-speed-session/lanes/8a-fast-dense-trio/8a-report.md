# Lane 8A — gfx906 offline verification

`8a.patch` is the tracked diff from `source/`. The four unbundled code objects, metadata and disassemblies are in `build/`; the input revision's objects compiled with the same flags are in `build/before/`. This is a candidate for `VJ_HY41_WIDE_DENSE=2`. Mode 1 still uses the previously selected paths. No GPU execution or timing was performed.

## Static results (old m12 → new m12)

|Kernel suffix (all m12)|VGPR|SGPR|LDS bytes|.text bytes|Threads|Static s_barrier sites|Grid waves M=8|Grid waves M=12|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|rows_q8s16|35→32|88→94|12288→4096|6384→5408|512→1024|1→6|384→1536|384→2304|
|rows_q8s8|34→32|88→94|12288→4096|6356→5220|512→512|1→2|384→768|384→1152|
|rmq (22 heads)|34→36|84→95|12288→4096|11304→9516|512→512|2→4|768→1472|800→2208|
|split_first2_walk4|63→33|61→36|9216→3072|8712→2948|192→768|1→1|720→5760|720→8640|

Zero SGPR spills, VGPR spills and private bytes. No direct-to-LDS loads. `build/verify.py` checks the emitted objects; see `build/resources.txt` for SHA-256 values and all RMQ head counts. `build/hazards.txt` records the repository's gfx9 ISA checks. The compiler's existing missed-unroll warning comes from `lin_row`'s optional QR loop in `vj_hy41_lin.hip:91`, not the Q/K dot loops.

These are **launched** waves, not residency or measured occupancy. With `T=ceil(M/4)`, Q8s launches `48*T` blocks for out, RMQ launches `4*nh*T+M` (only the products are tiled), and split launches `240*T`. The logical group boundaries and weight spans do not grow. `hy41_wide_step.hpp` and `hy41_synth_guard.hpp` already delegate native geometry validation to `dense_spans` in `hy41_wide_dense.hpp`.

## Tradeoffs

- The original dense 12 KiB allocation held partition sums, not weights. The rewrite streams packed weights to registers, with adjacent group IDs for different quartets of the same tile. This encourages, but cannot ensure, L2 reuse. The reference RMI kernel actually uses row-major grid sets, not adjacent quartets.
- Q8s retains one wave per k4 partition and its FP32 left fold. A 4×4×64 partial buffer is reused in place. There are no barriers inside the dot loop. Per workgroup the old Q8s16 ran 2/4 barriers at M=8/12 and Q8s8 ran 1/2. The new reductions run 6 and 2, respectively. RMQ uses 2 for Q, plus 1 for the reduced-Q broadcast on K groups. Norm groups are separate, with 1 barrier if the cache is live. The 4 RMQ sites are not 4 barriers on one path.
- Split keeps 16 FP32 inputs per lane and uses one token per three-wave walk rather than two tokens per walk. That increases weight requests relative to paired walk4; actual cache traffic is unknown. A single barrier precedes a single fold per output. Wave shuffles reuse the results for gate/up or both peer sends. The shared walk include change produced byte-identical `.text` in the legacy split-first walk, split-own, split-last, split-pick GLU and out-flat builds.

## Reproduction from the lane directory

`bash build/compile.sh .` uses `hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -I.` and extracts the gfx906 ELF from the HIP bundle. Run `python3 -B build/verify.py` and `python3 -B source/tools/hy41_hazard_check.py build/*.hsaco`.

`bash build/test.sh NAME` builds and runs `test_hy41_NAME` with `-O2 -ffp-contract=off -DHY41_EMU -fsanitize=address,undefined`. Use `dense_m12_rows`, `split_rmi_m12`, and `wide_step`. Use the default single-host-thread emulator: the DPP `g_rowx` buffers are not thread-local. Results are in `build/*.final.log` and `build/*.final.exit`. The first two suites compare bits for M=1..12. The wide-step suite checks planning, guarded spans, patch/replay and rollback, not numerical parity on a GPU.
