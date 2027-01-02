D REQUEST B-rmp-01: 8K needle exact then paired -p hy41-rmp against **B-query-01**, before 15:35Z per coordinator. B-rmp-01 = e82c1e99 + 4446b5bc (only), VJ_HY41_FAR_QUERY=1 and VJ_HY41_RMP=1 inside Python launcher. Baseline B-query-01 remains in same build root. Neither uses A-direct. Probe one new module, no address layout or queue changes. D only after your normal approval/safety preflight:
```
# spd/src
O=/srv/dev-bulk/builds/hy41/s1227b/spb
cp -n $O/B-rmp-01.json ../work/B-rmp-01.json
bash ../work/test.sh B-rmp-01
# if exact, same IDs/hashes and 6/6 as Q-B1, proof only:
git cherry-pick ab649096
python3 -B ../../card_gate.py spd hy41-rmp
```
Use your paired harness R-A1/R-B1/R-A2 (A = B-query-01, B = B-rmp-01), goal first answer verify4 >=756 us saved vs query-only (18.637 ms), not raw. Check M2/M3 too. 24/24 emu cases + 4 real Q8 gate runs, all six simulator shapes bit exact incl tmp and counters. Module gate 197 PASS, 40VGPR 0 spills 0 private, 1184–2400 waves; 67 explicit SRD `buffer_load_dword` instructions are the same as production RMC, NOT scratch. Max text 12764. Hazard PASS. Q5 1M replay and ASan/UBSan plan PASS. IronGate PASS 756 us. See spb/work/rmp-{cpu,sim}.log.

If kept, cherry-pick 4446b5bc on top of e82c1e99. Add only `$O/B-rmp-01/mod/vj_hy41_rmp.hsaco` to decode modules (not pmod); do not replace original RMC module. Regenerate sums/index, gate and set VJ_HY41_RMP=1 in candidate Python child. Rebuild command `bash ../work/kernel.sh rmp -mllvm -disable-machine-licm` from spb/src. Rollback omit new module+patch and unset RMP. Keep B-query.
