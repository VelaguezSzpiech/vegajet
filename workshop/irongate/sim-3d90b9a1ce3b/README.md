# IronGate simulator: how fast is this kernel on an MI50, without a card

Runs the real compiled kernels (.hsaco) of any model on the CPU, instruction by instruction, with the real arguments, weights and
addresses, and plays them through a model of one MI50: 60 units, 4 SIMDs each, local memory with 32 banks, address unit, three cache
levels, card memory. No model name, weight format or kernel name is built in. It cannot reach a card and needs no queue.

    /srv/dev/projects/irongate/sim/forecast PROGRAM ARGS...                       # table: us and busiest part of every kernel
    SUMMARY=lane/work/new.json /srv/dev/projects/irongate/sim/forecast PROGRAM ARGS...   # the same as a file, for the gate

PROGRAM is the probe you would send to the cards, unchanged: programs on core/kfd_runtime.cpp and HIP programs both work. Its own
MEASURED lines show the forecast, its own equality checks (bitEq, relL2) are real: the kernel was executed.

Several variants with the same kernel name in one program are listed as NAME [1], NAME [2] in the order of loading; in the summary NAME [2]@GROUPS.

## Reading the table
`busy`: share of the time each part works. arithm = vector instructions, local = LDS, loads = address unit, memory = card memory.
The largest number limits the kernel. All below 60 %: it waits (latency, too few waves, barriers). Two or three near 90 %: taking
work from only one of them gives nothing.

## How exact (25 December 2026, BEFORE any tuning to kernels; constants come from single-instruction tests)
| | mean error | worst |
|---|---|---|
| 32 kernel measurements never used for tuning (DeepSeek V4.1 Flash and Hy4.1, dense and experts, one and six rows) | 4.7 % | 15.1 % |
| 126 measurements of Hy4.1 expert kernels, five formats, blind test after the model was finished | 10.8 % | 28 % |
| 98 single-instruction tests | 5.9 % | 52 % |
**Memory channels, since version 8a40d2d72d96 (25 December, 05:35).** The numbers above belong to the version before. Card memory (32 channels) and level 2
(16 channels, 64 bytes each per cycle) switch every 4 KB with a hash of the address; waves that start at the same offset of a 4 KB grid collide.
Constants chosen on one half of the cases and tested on the other, both ways, with the same choice: error on the other half 12.2 -> 8.2 % and 10.6 -> 6.4 %.
Small Hy4.1 experts (17 cases) 17.3 -> 8.0 %, bias -17 -> -5 %. Price: DeepSeek kernels and single tests in the search (127 cases) 5.5 -> 6.6 %, bias +1.9 -> +3.0 %.
Not in the search: three Down kernels measured on a card, 135.1 / 87.6 / 127.5 us, forecast 138.6 / 86.1 / 123.2 (worst 3.4 %).
Known misses: output head at one row (900 groups) and gate/up Q1_0 and IQ1_S at one row, too fast by about 15 to 30 %.
In the older blind test nearly all forecasts are too FAST: complete kernels by about 7 %, kernels that only read memory by about 15 %.
Two versions of the same kernel: difference right within about 3 % of the kernel's time. Smaller differences are a tie.
Repeat: `python3 calib.py`. Old formula for comparison: 6 to 12 % at one row, 25 to 52 % with several rows.

## Rules of the hardware, measured (bench/ops1..3)
| What | Cycles of one unit per wave |
|---|---|
| vector instruction | 1.06 (64-bit multiply, mul_lo 2) |
| local read 4 bytes | 2 without conflicts; per half of 32 lanes the fullest of 32 banks counts, equal addresses are free |
| local read 8 / 16 bytes | 4 / 8 at least; at an address that is not a multiple of 8 / 16: **64** |
| read2, write2 | two single reads, one after the other |
| swizzle / bpermute | 2.2 / 6.1 |
| card-memory read, address unit | 4 for 1, 2, 4 bytes in one line; **16 for 8 or 16 bytes**, so always load 16, never 8; one per line when lanes are scattered (64 lines = 64) |
| latency L1 / L2 / card memory | 145 / 245 / 545 |
| level 2, card memory | 950 / 520 bytes per cycle for the whole card |
| starting waves | 0.72 ns per wave, launch 1.27 us, through HIP 2.47 us |

## Not covered
Exchange between cards, host time, copies over PCIe, heat and clock drops, kernels with scratch memory (refused).
Code in host memory (without VJ_CODE_VRAM=1) starts slower than forecast. Level 2 starts empty at every launch.
An instruction it does not know stops with rc=70; the numbers of that run are invalid. Tell the coordinator, do not guess.

## Whole engine
`engine.py TRACE.tsv MODULE_DIR` compares every kernel of a traced step (trace with launch arguments) with the forecast. Memory is empty there,
so kernels that read a task list from memory show too little; dense, attention output and state kernels are valid.
Simulations pause while a program holds two or more cards; `SIM_NOPAUSE=1` switches that off.

## Tuning was tried and rejected
Fitting the constants to 30 kernel cases made the 32 cases left out worse (mean 4.7 to 5.5 %, worst 15.1 to 12.7 %). The constants from the
single-instruction tests stay. Log: /srv/dev-bulk/irongate/calib-1225.out. Improve the model with a new measured rule, not with a fit.

## Values and repeated launches
Values are exact and reliable since 04:40 on 25 December. Before that, a probe that cycles through several inputs writing to ONE output could
show the result of the wrong launch (repeats were skipped). Now repeats are put off and run as soon as anyone reads or changes memory.
v_fma_mixlo/hi_f16, v_fma_f16 and v_pk_fma_f16 round once, like the card.

## New since 25 December, 10:55 (forecasts unchanged, values and limits corrected)
- WRONG VALUES before, without a word: sign flags (-x, |x|) on v_cndmask_b32, |x| on v_cvt_f32_f16, `clamp` on whole-number add/subtract and v_fma_mix_f32,
  DPP row_mask / bank_mask and rows without a source lane (such lanes keep their old value). A flag that nobody applies now stops with rc=70.
- New: all 32-bit local atomics with and without `_rtn`, d16 forms of local reads and writes, card-memory atomics umin smin xor cmpswap. s_memrealtime runs at 25 MHz.
- Groups that wait for each other: as many groups are alive as the card holds (waves, registers, local memory). If all of them wait: "deadlock ... the card holds N of the
  M groups at once". The time of a waiting group comes from the write it waits for, the polls of the CPU do not count.
  ESTIMATE only: no card measurement of a waiting kernel checked it, and it moves by about 2 % from run to run (pair kernel 41.0 to 41.7 us).
- The version covers emu.cpp, card.py, isa.py, record.py, fakekfd.cpp, fakehip.inc and the constants, and is fixed when a run starts.
- Missing waits (2026-12-25, after a page fault on card 0): loads give their value at once here, on the card later. A register whose load is still on its way and that is
  read or written before s_waitcnt covers it ends the launch: "v7 is used at 105148 before the load at 105140 has arrived: s_waitcnt missing" (rc=70; the numbers are
  code addresses). Compiled C++ is always right; the risk is inline assembly whose result register dies before the wait. Remedy: give the result to the wait as "+v".
  Not checked: implicit use of vcc, m0 and exec.
- Memory: traces are made and dropped while the clock runs. A launch of 3,120 groups that needed 3.9 GB takes 1.0 GB, same time to the last digit.
- Bounds: reads and writes behind the end of a buffer but in its last page give SIMULATOR WARNING (and `warnings` in the summary), beyond it rc=70 as before. Copies (HIP, copy engine,
  kfd_memcpy) are checked too. HIP programs: exact at once. Programs on kfd_runtime.cpp: only when built with core/sim_ranges.hpp (branch iq1m/clrule), else whole pages.
- Tests: tests/test_values.py, tests/bounds.sh. Measured cases: cases.py, table /srv/dev-bulk/irongate/cases.tsv; judge a new rule with judge_model.py.
- SIM_TL=FILE writes start and end of every instruction of one wave per group (from clattn).

## Rules still missing
- Loads issued after writes to another card wait in the same wave (Hy4.1 session, clocks in a kernel: 4.00 instead of 1.28 us until the first weights).
- Instruction fetch (Hy4.1 session, clocks in the real model, 14,760 launches per arm): a launch with ONE serial group and 5 KB of straight code takes 8.48 us with
  cold code, 3.52 us with full instruction caches, 4.16 us with the code in level 2. Default is fetch=0. For such launches, base and new:
  SIM_PAR='{"fetch": 545}' when the code comes from card memory (forecast +5.05 us, measured +5.0 to +5.3), '{"fetch": 100}' when it is in level 2 (+0.65 / +0.64).
  Cycles per new 64-byte line. Wrong for wide launches and for the serial end of a wide launch: keep 0 there.
- Memory: one launch may take SIM_MEM_GB (default 8) more than the process already has; beyond that the process dies alone (2026-12-25: a wrong grid took 45 GB and the PC with it).
- Addresses (version b7528db12e72, 2026-12-25 10:06): every read or write outside live memory ends the launch with its address and rc=70. Before that such accesses were silently ignored, so an older PASS says nothing about addresses.
