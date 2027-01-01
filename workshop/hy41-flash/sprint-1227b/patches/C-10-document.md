C-10 `f55badf4`, parent `08fb1383`. Independent offline checkpoint planning only: new core/hy41_document.hpp + tests/test_hy41_document.cpp, no production call or file importer. Can cherry-pick on bab54646. No new GPU launches, no device access, no speed claim for unique prompts. Rollback: omit or revert C-10.

From spc/src with `B=$DEV_BULK/builds/hy41/s1227b/spc; export TMPDIR=$B/tmp`:
```
../../heavy.sh clang++ -std=c++20 -O1 -g -fsanitize=address,undefined -I. tests/test_hy41_document.cpp -o $B/document && $B/document
../../heavy.sh g++ -std=c++20 -O2 -I. ../work/restore_sim.cpp -o $B/restore_sim && $B/restore_sim
```
`spc/work/document-test.log` PASS: 60 layout checks including all pool owners, mirrored/striped boundary, tails, invalid inputs, callback cancellation, bit-exact replica collapse and dissent fallback at up to 4 MiB/page. `spc/work/restore-sim.log` discrete-event estimate only (not GPU or disk timing): 4.28–10.78 s pipeline at 2 GB/s nominal for 980096 Q5 rows; 13.34–24.98 s serialized. 5.285 GiB/card; 6.711–17.025 GB payload. See DEEP-READING.md for exact integration conditions, identity and authentication; current RAM cache remains untouched.

C-11 on f55badf4 adds expansion after external authentication: noncanonical, skipped, duplicate, reordered, overlapping and truncated frames rejected before exposing any views. Same build/test as above, output `document2-test.log` PASS. No persistent file handling or device work; no latency credit beyond C-10 simulation. Revert C-11 before C-10.
