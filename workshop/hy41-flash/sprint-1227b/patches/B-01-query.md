**KEEP — D verified 8K Q8 A/B/A** (Q-A1/Q-B1/Q-A2): raw 10223/9752/10225 us; first answer M4 20403/18637/20413 us. Savings 472/1771 us. 1546 output IDs, 3 best-value hashes and 6/6 exact in each run. Candidate-only bundle `$DEV_BULK/builds/hy41/s1227b/spb/B-query-01` (NOT the later scratch build), SHA256 hy41_flash c53fa38e95b70fc663bebd3c578b45bf06ed162582452439e6d83000c438e984, query hsaco bd5e4d244859ee1b6fa05e89bf6f0739c2ccfe63fe24e4ed3638aded915673f8. D integrate only this code patch plus B-01-proof.patch if needed. No independent 1M result. See spb/work/RESULTS.md for split costs and conditions.

Parent 8c872fe2; commit e82c1e99. Off unless VJ_HY41_FAR_QUERY=1. One group/head/row replaces dense + stripe_query; no change to scan ABI. No grid sync. FP32 tree deliberately ascending XOR, different from query's wave_sum. Same scan scratch including kPT reset. 2047 near; 2048 and 2049 far (context must include position, all @k/lin/beside/q8s arms). most() shortens passes crossing a region. ffn_in is split_pick2 or split_pick2_list (not a dense product).

MEASURED 8K drafts card 0, sums over 12 sparse layers, M=1..4 (mri/1227/{launch_lists,passes_all}.csv): index_w = Q/K/norm + far_store + M*dense 918/1284/1662/2046 us; index_query = far_pack + M*stripe_query 314/433/547/662 us. DERIVED marginal 31.3/9.7 us/layer/row, NOT isolated kernel measurements: overlap, stamps, Q/K scaling confound attribution. Original ESTIMATE saving 0.3 ms raw, 1.0 ms M4 if projection overlaps well; superseded by the paired evidence above.

From spb/src at commit, O=/srv/dev-bulk/builds/hy41/s1227b/spb; export TMPDIR=$O/tmp. Reproduction:
```
bash ../work/kernel.sh far_query
python3 -B tools/hy41_hazard_check.py $O/k/vj_hy41_far_query.hsaco
../../heavy.sh clang++ -std=c++20 -O2 -march=native -ffp-contract=off -fno-stack-protector -DHY41_EMU -Itests/hy41_hip_emu -I. -o $O/emu_query tests/test_hy41_far_query.cpp -pthread -Wno-everything
../../heavy.sh timeout 90 $O/emu_query
bash ../work/obj.sh engine && bash ../work/link.sh
VJ_HY41_FAR_QUERY=1 VJ_HY41_PATCH_CHECK=1 EXTRA='--cache q5' LIMIT=120 bash ../work/replay_all.sh $O/query-replay-new.log 1048576 sw-bnd:zeros=2047:12: sw-at-7936:zeros=8000:16:
```
Reuse local mod (prod symlinks + new hsaco, local SHA256SUMS + index_all.txt) and pmod. PASS query2.log full scratch byte oracle M1-4 random, zero, junk and guards. 256 waves/row, 28 VGPR, no mul_lo/spills/scratch, hazard PASS, gate 196/196. query-replay2.log rc=0 all 2893 far plan samples per width/card equal incl tags. Initial 1M replay without --cache q5 correctly refused q8 capacity. Rollback: unset variable and omit new module, or use A. Launcher clears experiment variables; D bundle sets only the opt-in inside candidate Python runner.
