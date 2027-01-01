## State 25 December, before the pause (resume 13:00)
- Published: a890e46bd983 (values, memory, bounds), 3d90b9a1ce3b (missing s_waitcnt). simdev = sim. Scripts: /srv/dev-bulk/irongate/scripts (run.sh, same.py, e2e.sh, publish.sh).
- Fault of ops4 (11:01): inline load without wait, v7 reused for an address. Fixed, ops4b ran clean (parts W H R). Compare: ops4/cmp.py cards/ops4.log ops4/sim-SC.log ops4/S-*.log; cards/ops4b.log ops4/sim-WHR.log.
- MEASURED on the card, against the rules of the simulator:
  1. Translation in pages of 4 KB REFUTED: 64 pages per read (stride 4160) 64.2 us, rule with 48 pages 233.6, without 61.8. Same for 64 pages of 64 KB. 64 pages of 2 MB: 292 us, so a small table of 2 MB pages exists (more than 16 entries: hop over 16 pages free, over 256 pages +40 ns per read).
  2. Level 1 sets follow plain address bits: stride 1024/2048/4096/6144/6400 96/110/134/109/107 us, all others 64; simulator (hash) 62 for all. l1_plain=1 alone gives 149 only at 48 groups, 62 at one group: the cost of a conflict is missing.
  3. s_nop 15 costs about 64 cycles (4 per count), simulator about 5.
  4. Waves on the card at once: 1,920 fit, 2,400 do not (simulator: 2,400). So the deadlock limit is too generous.
  5. Host reads: 240 groups x 16 x 64 lines 1,245 us against 19.5 simulated, about 12.6 GB/s; one dependent host read 1.1 us (70.7 us / 64) against 0.46 card.
  6. Cold code: 5 KB costs about 6 us more on units that do not have it (1 and 60 groups), nothing visible at 360.
- Next: rules 2 to 5 into simdev, choose on one half of cases.tsv, judge on the other; Down one-row (20.8 / 20.0 / 25.9 us) as untouched test; stores too cheap (cldense r64_mv); whole step (mega14 traces).
- Space: mine and removable: /srv/dev-bulk/irongate/traces/ops2 (4.1 GB, can be made again from ops2), traces/lane12 (125 MB), cand (1 MB). NOT mine, used by calib.py/judge_model.py: kexp 2.7, hist 1.5, q8 0.6, fold 0.4 GB.
  7. Reads behind writes: no clear wait of its own (60 groups, 32 card writes: reads first or writes first 21.1 / 20.3 us). But 8 reads per wave with waves 64 KB apart take about 17,300 clocks against 176 simulated, even without writes: addresses 64 KB apart collide (level 2 or memory channel). Probably the same reason as stride 65600 x48 (671 us against 81). Writes to host memory: 32 per wave from 60 groups 389 us against 7.8.

## 12-25 RESET: state at hand-over
Published simulator: 3d90b9a1ce3b, unchanged. Work in progress ONLY in irongate/simdev (not in sim/VERSIONS), copy of the difference: src/tools/irongate/simdev-wip.patch.
In simdev: v_frexp_*, v_cmp_class_f64, refusal of groups larger than compiled, 1,920 waves at most (tests/test_values.py ALL PASS); shared scalar cache behind sm_* constants, OFF by default, not yet judged on all left-out kernels. It does not explain ov1 (121 us simulated, 175 on the card).
### Measured limits of one card (MEASURED unless marked; 1,725 MHz)
| what | value | source |
|---|---|---|
| scalar reads that hit, 60 x 16 waves | 11.9 lines/cycle (16 B reads), 8.7 (64 B reads) | cards/ops5.log |
| scalar reads that miss 16 KB, level 2 answers | 2.0 lines/cycle (64 B reads), 2.9 (4 or 16 B) | ops5 |
| scalar reads of new lines all the time | 1.3 (64 B), 1.6 (4 B) lines/cycle | ops5 |
| one cache alone, misses | about 12 cycles per 64 B line, 6 per small read (DERIVED) | ops5 |
| 864 groups of 1 wave, 32 KB each: all the same / 60 / 24 / 12 / 3 neighbours share / none | 55.0 / 90.4 / 101.8 / 107.5 / 134.9 / 201.8 us | cards/ops6.log |
| 60 groups x 16 waves, each group its own 32 KB | 59.8 us; 12 groups share 53.9 | ops6 |
| placement | consecutive groups go to the 4 engines in turn, then to the next unit: k, k+4, k+8 are neighbours. Share activations INSIDE a group, not between groups | ops6 |
| waves on the card at once | 1,920 fit, 2,400 do not | cards/ops4b.log |
| host memory: reads / one dependent read | about 12.6 GB/s / 1.1 us (card memory 0.46) | ops4b |
| host writes, 60 groups, 32 per wave | 389 us, card memory 7.8 | ops4b |
| code not in the instruction cache, 5 KB | about +6 us at 1 and 60 groups, 0 at 360 | cards/ops4.log |
| reads 64 KB apart, 48 groups | 671 us against 81 | ops4 |
| end of a launch to the next | about 1.9 us per launch (traces of the pair kernels) | UPDATE 145 ff. |
| card memory, streaming rate | NOT measured by this lane; 842 GB/s is the number of the gate | - |
