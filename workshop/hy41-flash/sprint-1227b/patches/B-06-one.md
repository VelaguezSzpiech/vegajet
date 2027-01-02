# Restore one-row dispatch at far positions (M1 only)

**KEEP, D measured T-A1/B1/A2 vs B-query at 8K**: raw 9760/8839/9751 us, mean saving 916.5 us. Raw rate 101.6/111.7/101.6 tok/s. All outputs and hashes equal, 6/6. See spb/work/ROUND2.md. B-05 never changes M1.

Parent ab649096, host-only 304b04fb + proof e45ed2e9. B-both-01 = B-01 + B-05 (M2–4) + B-06 (M1). D request B-both.md. Separate forecasts, do not add them. Enable VJ_HY41_FAR_ONE=1 in Python child; unset to roll back. No additional device modules. Reuses the existing short-step arm and all checks. `@last` age, tail and exchange/tag logic unchanged. Far correction accepts `lin_in16` and `lin_in4_t` inputs and `lin_qk_t`; the latter must be patched to stage_pos, not the global position. This is the essential difference between the short and long forms. Query, store, pack, scan and merge remain in the same order with identical data and defaults. Neither prefill nor high-width dispatch is changed.

MEASURED card0 8K raw has 609 launches/573 stamp groups in MRI before B-01. In particular 41 extra FFN launches and 8 extra Engram launches vs the shipped short forms. Cost comparison (short→8K raw stamped us; not an isolated gain): FFN first+choice 707.7→936.0, out 482.7→533.2, value 277.6→340.9. Only attention contributes to forecast. The synthetic same-position CPU ISA replay (spb/work/one-sim.log) shows 38.78→25.55 us on 11-head sparse and 34.26→27.04 on 22-head window; 10-head sparse 37.65→25.28, 21-head window 34.11→23.95. DERIVED 252 us/step: 70% of minimum simulated per-shape difference × 12/30 layers, floor averaged per layer, no additional credit. Baseline 9752 us Q-B1. Refute any different bit or less than 252 us on raw, no claim at other widths.

From spb/src:
```
O=$DEV_BULK/builds/hy41/s1227b/spb; export TMPDIR=$O/tmp; R=/opt/rocm-6.4.1
../../heavy.sh g++ -std=c++20 -I. -Iinclude -O1 -fsanitize=address,undefined -fno-omit-frame-pointer tests/test_hy41_far_one.cpp -o $O/one_plan
../../heavy.sh timeout 120 $O/one_plan
../../heavy.sh g++ -std=c++20 -w -O2 -I. -D__HIP_PLATFORM_AMD__ -I$R/include ../work/one.cpp -Wl,-rpath,$R/lib -L$R/lib -lamdhip64 -o $O/probe_one
for h in 11 22 10 21; do ../../sim.sh timeout 280 /srv/dev/projects/irongate/sim/forecast $O/probe_one $h $((8190+h%4)) $O/mod; done
bash ../work/obj.sh engine && bash ../work/link.sh
export VJ_HY41_FAR_ONE=1 VJ_HY41_FAR_QUERY=1 VJ_HY41_PATCH_CHECK=1 LIMIT=280
EXTRA='--cache q5' bash ../work/replay_all.sh $O/one-new.log 1048576 sw-bnd:zeros=2047:32: sw-at-7936:zeros=8000:48: sw-at-199936:zeros=200000:16: sw-at-980032:zeros=980096:16:
VJ_HY41_RMP=1 EXTRA='--cache q8' bash ../work/replay_all.sh $O/both-new.log 32768 sw-bnd:zeros=2047:32: sw-at-7936:zeros=8000:48: sw-at-24576:zeros=24640:16:
python3 -B ../../card_gate.py spb hy41-far-one
```
PASS 12288 fresh vs cached lists on 3 cards, both query forms, tails, all phases; 4 simulator shapes exact incl q/k, stage/region, output, counters, ordered gate reduction and guards. Host replay individual Q5 1M 2893 plan samples/card/width, joint Q8 32K 2072 samples/card/width, rc0. No inference speed from stand-in. Real device exactness and paired screen required.
