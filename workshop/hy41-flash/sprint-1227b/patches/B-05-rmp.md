# RMP — private-region far attention

**KEEP, D measured T-A1/B1/A2 vs B-query at 8K**: M4 18646/17705/18622 us, mean saving 929 us. M2/3 first 259/528.5 us saved. Second answer M2/3/4 278/571/971 us saved. All outputs and hashes equal, 6/6. See spb/work/ROUND2.md. B-06 only acts on M1.

Parent e82c1e99, implementation 4446b5bc, proof ab649096. Use B-05-rmp.patch then B-05-proof.patch. Candidate B-rmp-01, request B-rmp.md for D. No gain credited until paired. No raw change. VJ_HY41_RMP=1, unset to roll back. Add only vj_hy41_rmp.hsaco and rebuild engine + manifest; do not replace RMC (the header-body switch leaves all old instantiations untouched).

MEASURED card 0, mri/1227/{passes_all,launch_lists}.csv via spb/work/rank.py. 8K/200K draft passes grow 10185/11475 us plain M1→4, sums of stamped means grow 10148/11387. Different populations: not additive across cards or to plain medians. `attend+gate+index_store` (stale label: store=0 here) grows 1492/1490 us, 12→48 lin_beside. Private selected regions, including a pool wrap, prevent the standard shared-cache merge. Window already merged into 30 rmc_win_k4, RMQ 42 and far store 12 launches not 4x. Gather 284/265 us growth but dedup saved at most 58 us simulated even at full overlap, not worth a load. Full per-part and launch counts in spb/work/rank.log. Raw fixed launches include 42 q/k/norm, 42 attention+gate, 79 site4, 41 each split_first2 and split_pick2, 42 values. The unmerged `ffn_in` is choice, not a dense GEMV.

One launch per affected sparse layer. Grid starts with existing RMC gate groups then 64 groups per token (32 partial sums × 2 chunks of eight heads). Each group uses a single row's private cache with independently wrapped position `2044 + ((pos + row) % 4)`. Original four 16-position blocks per partial, same arithmetic, write order per head and reduction tree. No cross-token KV, done flag or scratch sharing. Requires the 10/11-head shape, exact region pitch, Q8 gate and row pitches, every original BesideKA reconstructed byte-for-byte, else falls back. No fence or exchange change. Preserve K1, near, selected cache contents, rejection and raw paths. Allocates no extra per-row or per-layer buffers.

SIMULATED with CPU forecast d6476e8ccf61, identical results. Serialized 11-head M2 77.97→48.03, M3 116.58→58.14, M4 155.12→69.83 us/layer; 10-head M4 151.26→64.81. DERIVED 756 us/pass at M4: leave 25% of smaller simulated difference uncredited then floor to 63 us × 12. Plain baseline Q-B1 18637 us. Refute on any different bit or under 756 us saved. No speed claim on raw or 1M.

## Reproduce from spb/src
```
O=$DEV_BULK/builds/hy41/s1227b/spb; P=$DEV_BULK/builds/hy41/prod; export TMPDIR=$O/tmp; R=/opt/rocm-6.4.1
bash ../work/kernel.sh rmp -mllvm -disable-machine-licm
python3 -B tools/hy41_hazard_check.py $O/k/vj_hy41_rmp.hsaco
$R/llvm/bin/llvm-readelf -n $O/k/vj_hy41_rmp.hsaco
../../heavy.sh clang++ -std=c++20 -O2 -march=native -ffp-contract=off -fno-stack-protector -DHY41_EMU -DHY41_EMU_THREADS=3 -I. -o $O/emu_rmp tests/test_hy41_rmp.cpp -pthread -Wno-everything
for k in 4 3 2; do for h in 10 11; do for p in 0 1 2 3; do ../../heavy.sh timeout 120 $O/emu_rmp $k $h $p; done; done; done
# Optional real gate oracle: also pass -DHY41_RMP_REAL -Iinclude and link $P/obj/gguf_reader.o, export HY41_PART1 pointing at first GGUF shard.
../../heavy.sh g++ -std=c++20 -I. -Iinclude -O1 -fsanitize=address,undefined -fno-omit-frame-pointer tests/test_hy41_rmp_plan.cpp -o $O/rmp_plan && $O/rmp_plan
../../heavy.sh g++ -std=c++20 -w -O2 -I. -D__HIP_PLATFORM_AMD__ -I$R/include tests/test_hy41_rmp.cpp -Wl,-rpath,$R/lib -L$R/lib -lamdhip64 -o $O/probe_rmp
for k in 4 3 2; do for h in 11 10; do ../../sim.sh timeout 300 /srv/dev/projects/irongate/sim/forecast $O/probe_rmp $k $h $(((k+h)%4)) $O/mod; done; done
bash ../work/obj.sh engine && bash ../work/link.sh
VJ_HY41_RMP=1 VJ_HY41_FAR_QUERY=1 VJ_HY41_PATCH_CHECK=1 EXTRA='--cache q5' LIMIT=280 bash ../work/replay_all.sh $O/rmp-new.log 1048576 sw-bnd:zeros=2047:32: sw-at-7936:zeros=8000:48: sw-at-199936:zeros=200000:16: sw-at-980032:zeros=980096:16:
python3 -B ../../card_gate.py spb hy41-rmp
```
Gate: 40 VGPR, 0 private bytes, 0 SGPR/VGPR spills, 0 v_mul_lo, text 10804/12764/10784, 1184–2400 waves. The generic attn/work/check.py flags every `buffer_load` as scratch; here all 67 are explicit SRD reads from preloaded Q and reduction scratch arrays in global memory, exactly as in the released RMC implementation. No `scratch_` or buffer stores; llvm metadata + real runtime gate 197/197 PASS, hazard PASS all. CPU emu 24/24 plus 4 real gate cases, all bytes including lat/gate/tmp/done junk guards; ASan/UBSan 162 rows and malformed inputs PASS; Q5 replay rc0, 2893 plan samples per width/card equal incl 980K dispatch. No stand-in speed claims. Logs spb/work/rmp-{cpu,sim}.log and bulk rmp-{real,plan,replay,hazard1}.log, tmp/rmp-gate.log.
