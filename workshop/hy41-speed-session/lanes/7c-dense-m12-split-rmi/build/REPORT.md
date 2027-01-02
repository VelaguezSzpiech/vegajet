# Lane 7C — offline gfx906 (ROCm 6.4.1), base 9e5b17b

`../7c.patch` adds four standalone entry points, a common ABI and RMI dot helper, the gate registrations and a CPU wave64 test. No host planner, existing ABI or old kernel was changed. Do not use the old four-row inbox allocation for a 12-row launch.

## Launch contract and static read accounting

The ABI is in `source/ops/kernels/vj_hy41_split_rmi_m12_abi.hpp`. All grids are 1D (gy = gz = 1); rows = 1..12. The counts below are unique logical weight bytes addressed by the compiled algorithm, **not** measured HBM transactions.

* `vj_hy41_rmi_in4_m12(RmiInM12KA)`: one 256-thread group per 64-output tile of the concatenated input projections. Four waves, each owning 12 records. For each of 64 lanes: one dword scale pair and four 16-byte vectors per record. 4×12×64×68 = 208896 bytes/tile, plus 256 bytes once for the diagonal of a Q tile. No row or stage split of the ordered scale chain. The Q output wave alone owns that diagonal.
* `vj_hy41_rmi_val_m12(RmiValM12KA)`: `nh*4` groups of 1024. The 16 waves own 16 disjoint half-records (32 quant bytes and one 16-bit scale per lane), 16×64×34 = 34816 bytes/tile. Four stages pass each ordered chain through LDS. Both RMI kernels convert the four signed bytes of each word once and broadcast them to successive activation quartets. The final partial quartet uses only valid input addresses. Preserve the existing agent acquire before reading immutable activations through scalar loads.
* `vj_hy41_split_first2_walk4_m12(SplitFirstM12KA)`: 240 groups of 192 threads, same walk plan as the old walk4, using only the three live segments. Each pair of matrix rows is fetched and unpacked before the loop over tokens. BF16: 192×2×16 = 6144 bytes per matrix row. Q8: 192×16 + 96×2 = 3264 bytes; only even lanes load the shared scale, followed by quad broadcast. No speculative fetch of the last row again. Rereading activations across matrix-row pairs is a performance tradeoff. Each segment uses its own output step.
* `vj_hy41_split_pick2_m12(SplitPickM12KA)`: **one** group of 512, not `rows` groups. There is no weight matrix. One 2048-byte bias read before the row loop. Expert weights are referenced by address only. Retains the cell timeout, status, ordering, tie breaks, scaling and fallback slots. Choice runs sequentially across tokens in order to reuse bias; timing vs independent groups is unknown.

Split inbox per destination: use `split_r_box(layer,sender)` + `r*58240`. Row stride includes 29568 bytes of A plus 28672 rounded bytes of B; both parities, all senders. Existing four-row allocation 3909632 is short by 465920 bytes. Map and initialize 4375552 bytes/card for 12, and allocate the corresponding token buffers. Tag and step requirements are documented in the ABI. A change to this allocation alone does not widen any other legacy step.

## Evidence

`compile.sh` uses the requested genco flags and emits `.notes` and `.isa`. Baseline compilation with the same flags: `base.log`, `baseline/`. See `gate.log` (strict gate using this checkout's manifest, ABI sizes and ISA scanner), `hazard.log`, `emu.log` and `SHA256SUMS`. The optional diagnostic `audit.log` reports no hazards or outstanding terminal drains but flags low static dwordx4/wait ratios; those are not timing measurements. The repository-wide privacy audit reports existing unrelated matches and lacks its historical baseline; the eight changed paths have no matches. No hardware runs, speed claims or silicon parity claims.

From the lane root, with temporary files directed to `build/`:

```sh
export TMPDIR="$PWD/build" HOME="$PWD/build"
bash build/compile.sh rmi_in4_m12 rmi_val_m12 split_first2_walk4_m12 split_pick2_m12
bash build/gate.sh
python3 -B source/tools/hy41_hazard_check.py build/*_m12.hsaco
g++ -std=c++20 -O2 -ffp-contract=off -DHY41_EMU -fsanitize=address,undefined -fno-sanitize-recover=all -Isource source/tests/test_hy41_split_rmi_m12.cpp -o build/test_m12 -Wno-attributes
build/test_m12
```
