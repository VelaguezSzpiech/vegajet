# NOTES clrace6
2026-12-25 13:50 clrace6, cycle 1 (A4/A5, card 0's own work)
- MEASURED (mega15e trace, 1 row): card 0 kernels 10,237 us, cards 1/2 7,518 / 7,450. Selector layers: peers wait about 85 us in each of 8 layers.
- Design rawpost (bit 47): commit dc02e866 on iq1m/clrace6. post_raw + mixpair_qa_raw (last group does state_prepare) + mixpair_gu_raw + pull_y.
- CPU tests pass (work/cpu_tests.log). Kernel bit equality: work/front/c3.log, was still in the simulator queue.
- Kernel folder work/mod/f1 (m15 + front, front_gu), engine work/b/r1. Probe: work/front/chain.cpp.
- First probe run (c2.log): card-0 front equal in all bytes; in the middle part streams, y and the row on the peer were equal, the gate/up product DIFFERED (byte 122880 on).
  Suspected cause, NOT confirmed until c3.log passes: gate/up was built with contraction off. Now an own file (front_gu.hip) with the default.
2026-12-25 14:00 DERIVED prices (wi.py on mega15e, base 10,731 us): rawpost -390 to -463 us per step (-325 if qa_raw is as slow as in the worst order of c2); without pull_y -405.
- Next structure: index and compressor products of the 8 selector layers on card 1 (0.4 GB free there) while card 0 runs QA: -156 to -199 on top of rawpost (DERIVED; idx_q_b reads the packed row, so that part can only start after the QA norm).
- Card command ready: raw1.sh (base/raw/base/raw, S302, engine b/raw1 = dc02e866, kernels mod/f1). Dry run and preflight pass. Not started.
2026-12-25 STOPPED by the reset (one track at a time, TRACK.md)
- State: iq1m/clrace6 dc02e866, switch rawpost (bit 47), off by default. Engine b/raw1, kernels mod/f1, card script raw1.sh. No card run was made.
- OPEN: bit equality of the current kernels is NOT shown. c3.log never got a simulator slot and was stopped. The older build (c2.log) was equal in the card-0 front but DIFFERED in the gate/up product.
  Before any card run: cd front; ./sim.sh c3.log ./chain2 --gpu .../clkern/work/pair/in.bin .../clmega/work/mod/m15 -1 ./front.hsaco ./fr.hsaco ./fg.hsaco must print PASS bit-equal. proofs/rawpost does not exist yet.
- MEASURED (trace mega15e, one row): card 0 kernels 10,237 us per step, cards 1 and 2 7,518 and 7,450.
- DERIVED only: rawpost -390 to -463 us, selector products on card 1 another -156 to -199 us. Together under 1 ms.
