A-06-merges.patch parent 398ba277, commit 061bbe5f; proof only A-07-merge-proof.patch 38c8bc01. OFF by default, VJ_HY41_MERGE_ROWS=1. One 256-thread group per query (4/8/12/16 total waves), 39 VGPR, text 5260B, no spills/scratch, hazard PASS. Coordinator's conditional control-kernel exemption applies only with simulator and not-slower paired device run. No acceptance on the CPU alone.

Every row still has its own 3 sender lists, exact polling, check, tag, status and kth_best tie rule. The far path does not deal mirrored picks or repartition striped picks: every card consumes the same list. Replace the contended winner count and two prefixes per 256 inputs by 24 wave masks and an exclusive scan of their sizes, then compact the chosen pools in sender-major input order. Append own as before. No new fences; existing barrier before merge and before gather. Legacy merge remains available.

MEASURED 8K card 0 index_merge M1/2/3/4 386/684/990/1287 us stamped, not pure kernel cost. SIMULATED with ready cells M1 22.75->12.91 us, M4 4x22.52->12.91 per layer, same cells, simulator omits waits. ESTIMATE 0.386ms per M4 verify, conservatively credit 2/4 singles. No raw or deep speed claim. A-merges-01 isolates the merge switch; contains A-04's disabled prepared-screen branch. Rollback: unset flag or use immutable A. Do not mix with other candidates for the first pair.

From spa/src at 38c8bc01:
```
O=/srv/dev-bulk/builds/hy41/s1227b/spa; M=$O/merge-run; S=/srv/dev/projects/irongate/sim; export TMPDIR=$O/tmp
BUILD=merge bash ../work/kernel.sh stripe_index
bash ../work/test.sh merges
../../heavy.sh clang++ -O2 -std=c++20 -ffp-contract=off -I. -D__HIP_PLATFORM_AMD__ -I/opt/rocm-6.4.1/include tests/test_hy41_merges.cpp $S/fakekfd.so -o $O/sim-merge -Wno-everything
SIM_WORKERS=4 ../../sim.sh timeout 180 $S/forecast $O/sim-merge $O/merge/vj_hy41_stripe_index.hsaco 8191 4
bash ../work/merge-obj.sh engine && bash ../work/merge-link.sh
# merge-run/mod: prod symlinks except local merge/vj_hy41_stripe_index.hsaco + local SHA256SUMS; append vj_hy41_far_merges 256 256 to A-04 replay index.
VJ_HY41_DIRECT=4 VJ_HY41_SCREEN_ROWS=1 VJ_HY41_MERGE_ROWS=1 VJ_HY41_PATCH_CHECK=1 EXTRA='--cache q5' LIMIT=120 bash ../work/merge-replay_all.sh $M/new.log 1048576 sw-bnd:zeros=2047:12: sw-at-7936:zeros=8000:16:
python3 -B ../../card_gate.py spa hy41-merges
```
PASS CPU 240 rows, independent sort plus native output incl stripes, exact ties, randomized, guard canaries; sim M1,M4 exact; module gate 195/195. Q5 1M replay rc0, all @keep samples matched or remerged by shape, no out-of-buffer uploads. See spa/work/merges-{check,sim}.log and requests/A-merges.md. Use only if D's paired screen passes.
