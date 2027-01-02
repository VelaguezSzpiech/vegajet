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
In the blind test nearly all forecasts are too FAST: complete kernels by about 7 %, kernels that only read memory by about 15 %. A memory rule is still missing.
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
