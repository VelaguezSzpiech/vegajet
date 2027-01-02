# Sparse attention chunk replay

The benchmark reads the M30 captures in `../merit/att0.bin` and `../merit/att1.bin`. It validates packed ten-lane K8V4 data and checks candidate chunk output against the recorded partials and statistics. The CPU path validates the capture layout, selected rows, finite reference values, query and KV scales, and full zero-filled sparse cache image. It does not execute attention.

## Offline checks

Run these commands from this directory.

```bash
./host
python3 -IB test.py
./bench --cpu
```

The optional form `./bench --cpu path/to/att0.bin path/to/att1.bin` accepts alternative captures with the same format. `abi.txt` lists the 232-byte explicit argument size for both kernels. Use the existing strict gate with the relevant candidate source and code object before screening.

## Card 0 check

From inside a verified Card 0 grant at 175 W and 1140 MHz MCLK, run `job` with the candidate code objects as positional arguments. It accepts both relative and absolute paths. Save combined stdout and stderr. The launcher retains the grant's device visibility, checks the lease and runs the guard and benchmark in the foreground. Stop on any thermal pause, 88 °C junction, 71 °C HBM, VRAM above 30.2 GiB, nonzero UE/DE, or cap or clock mismatch. The engine's stricter configured thresholds remain active.

* Each rank is replayed separately on Card 0. Head counts are 6 and 5. Each width uses every lane, with one additional query for each of the first M mod 10 lanes. The widths are 14, 15, 20 and 30.
* The original `vj_m5n_attn_chunk_lanes` gets 24,576 bytes dynamic LDS. Each `vj_m5n_full_chunk` candidate gets zero dynamic LDS. All launches use M × 16 groups of 256 threads.
* The host uploads one zero-filled 1,003,520,000-byte KV image and duplicates it twice on device. Timed launches rotate the three device addresses. Every trial runs 36 paired measurements. AB and BA order each occur 18 times. Each kernel sees every cache replica twelve times.
* A warmup of each kernel is checked before timing. Each of the 72 timed launches writes an independent guarded buffer. All partial and stat bits are compared against the finite references after the timing block. A NaN poison marks unfilled outputs and canaries. A mismatched byte or overwritten guard fails the job.
* `python3 -IB report.py path/to/combined.log` validates the complete record and recomputes medians, paired differences and the 10th and 90th percentiles. The estimated eight-call delta uses the 96 attention chunk launches per 12 observed profiled steps. Rank timings are concurrent in production, so avoid adding their savings. A real multirank whole-step measurement decides promotion.

