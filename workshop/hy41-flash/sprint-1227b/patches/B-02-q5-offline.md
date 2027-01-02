Parent 88014de5; 6fb5fba0. OFFLINE ONLY, do not integrate. VJ_HY41_FAR_FAN=1 merges 2–4 Q5 gathers. Each group handles one of 256 disjoint buckets. LDS stores rank+1 by pool/row; merge guarantees unique IDs per row. Every selected pool unpacked once and scattered to every original rank. No reordering, no reuse across steps, no additional global memory, unchanged pre/post barriers. Other formats, M1, or mismatched cache pointers fall back.

From spb/src, O=/srv/dev-bulk/builds/hy41/s1227b/spb; export TMPDIR=$O/tmp. Commands:
```
bash ../work/kernel.sh far_fan
python3 -B tools/hy41_hazard_check.py $O/k/vj_hy41_far_fan.hsaco
../../heavy.sh clang++ -std=c++20 -O2 -march=native -ffp-contract=off -fno-stack-protector -DHY41_EMU -DHY41_EMU_ONE_THREAD -Itests/hy41_hip_emu -I. -o $O/emu_fan tests/test_hy41_far_fan.cpp -pthread -Wno-everything
../../heavy.sh timeout 90 $O/emu_fan
for n in 512 128; do FAN=$n ../../sim.sh timeout 180 /srv/dev/projects/irongate/sim/forecast $O/probe2 $O/mod 4; done
VJ_HY41_FAR_FAN=1 VJ_HY41_FAR_QUERY=1 VJ_HY41_PATCH_CHECK=1 EXTRA='--cache q5' bash ../work/replay_all.sh $O/fan-new.log 1048576 sw-bnd:zeros=2047:12: sw-at-7936:zeros=8000:16:
```
PASS fan.log, fan-isa.log, fansim.log, fan-replay.log. 40 VGPR 0 spills/scratch/hazards/mul_lo, 1024 waves; exact bytes with junk and shuffled identical/partial/disjoint sets, 2893 plan samples/card/width. SIMULATED M4 512 shared pools 31.43→26.62 us/layer (58 us saved/pass); 128 shared 31.65→33.55 (23 us loss/pass). Overlap not observed in real logs; the extra indexing is not justified. Rollback: unset flag, omit module and patch.
