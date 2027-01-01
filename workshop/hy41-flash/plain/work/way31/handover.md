
## 12-26 plain: way 31 rows128all (128 rows with everything of way 26), run rows128all1920a, then the text ends
128 rows of v13 and v14 were refused because of other sums; this form has the sums of 64 rows.
Commit 8c01a729, branch hy41/plain-way31 (from caad8543 with 0184371d merged). Build /srv/dev-bulk/builds/hy41/plain/engine_way31, SHA256SUMS in mod/. No new kernel: 22 modules byte-equal to split10/be2, rows128 to engine_rows2. Proof hy41-prefill-rows128all (branch hy41/plain).
PROOF: plain/work/way31/check.log (ALL PASS, checked.ok). SIMULATED: 41 cases on machine code with real weights, 3 planted errors differ. 78 of 78 plants as wanted. Lists of ways 20 22 26 30 and exact64 byte-equal to split10/be2, way 29 (text and ends) to engine_rows2. Replays clean; the stand-in has only zeros, so it proves lists, addresses and schedule, no numbers.
TO REVIEW: tools/hy41_prefill_engine.cpp: kRows128Base and kWaySwitches (one line plus the table), check_attend, check_small, check_latents, check_rows128 with the number of rows. Nothing changes in who waits for whom: the lists of 29 are those of engine_rows2, the exchange module is the same.
START 1: plain/work/way31/run_way31.sh rows128all1920a   (exact64, 29, 31; PAUSE 14; at least 30 us a token less than 29 in both directions, all bits)
START 2: KEEP: plain/work/way31/run_ends31.sh both rows-ends31a      not KEEP: plain/work/way31/run_ends31.sh 29 rows-ends29a
Both refuse to start above 50 C memory. Rests 2, 3, 97 behind 128 rows are not run (covered at 64 rows only, ends26a).
