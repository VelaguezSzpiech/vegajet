# Lane 1b — compact_down M2–12

**Offline candidate only. DROP for promotion pending measurements.** No simulator or card runs by this lane, no speedup claimed. `../../SCOREBOARD.md:127–135` attributes 0.982 ms at M4, 1.507 ms at M8 and 2.065 ms at M12 to the fused entry, not the isolated product. A 0.2 ms saving would require ~20.4% of the M4 attribution (~7.14 µs per layer across 28 layers). Neither a resource gate nor this isolated replay proves that.

## Staging and integration

- Only production copy: `ops/kernels/m5n/vj_m5n_compact.hip`, relative to `/srv/dev/projects/m5n-fast`. Copy that file to the same relative path in an integration tree. From its root apply `patch -p1 < /srv/dev-bulk/builds/m5n/fast/team/compact/runtime.diff`. The separate diff affects only `tools/m5n/{build_engine.sh,vj_m5n_engine.cpp}`. No changes were applied to the source tree, index or ledgers.
- Rebuild the existing packed engine with its usual options. The diff builds `long20_vj_m5n_lowdown4.co` and, for fused FP16 rows, `long20_vj_m5n_lowrow4.co`. They correspond to `low.co` and `rowlow.co` here. **Do not overwrite stock modules.** Enable at engine startup with `M5N_LOW_DOWN=1`; unset or any other value uses stock. The loader only requests the new modules when enabled. Use separate engine processes when switching.
- Same `vj_m5n_compact_down`, 352 explicit kernarg bytes, 1024 threads, `M + 3*item_capacity(M)` groups. Only `exchange_overlapped_fast`, single chunk, group 4, M2–12, hs 1344/1376, one read and null `mix.u2`. The last two conditions are device assumptions protected by the host guard, not a general-purpose replacement. Existing `rows_down` selects the corresponding FP16 module; INT8 row packets stay stock. No exchange layout, tags, placement, AR system flags, routing or up changes.

## Change and risk

One K fragment per trip instead of two, 32 VGPR cap, 128-bit reads of the existing shared Q data (no extra staging), no dummy fourth token for nt=3, and fewer decode scheduling barriers for singleton groups. The original FP16 exchange and write-mix functions are inlined with the actual one-read/no-second-update contract. K order within each lane, nibble permutation, signed dot, shift, scale product, FMA, XOR 1 then 2, and slot stores remain unchanged.

Stock uses 47 VGPR. At 32 VGPR the register budget permits two rather than one 16-wave groups per CU (capacity, not measured occupancy). Example: capture 6 prefix M4 gives 24 items or 72 productive product groups; capture 4 gives 15 or 45. A second group may hide waits and smooth tails, but on lighter grids lost memory-level parallelism can cost more. The exact nt=3 path does nothing for samples with zero triples. Test both. No timing inference from instruction count.

## Offline checks completed here

| module | VGPR / SGPR | LDS B | text B | scratch / SGPR spills / VGPR spills |
|---|---:|---:|---:|---:|
| low.co | 32 / 36 | 6464 | 8392 | 0 / 0 / 0 |
| rowlow.co | 32 / 36 | 6468 | 8608 | 0 / 0 / 0 |

- `build.log`, `*.gate`, `*.isa`: strict gate max 40, explicit ABI required; `gate.py` also checks metadata and follows disassembled branches to cover all four dot loops (8/16/24/32 dot4 per trip), rejecting full integer mul32. Setup uses u24 row indexing. `poll.log`: stock poll checker 1 poll, 0 bad. `off.log`: switch-off plain and row objects byte-identical to stock. `runtime.log`: patch applies without fuzz, shell syntax and packed C++ syntax plain/FP16/INT8 pass; not a linked full-engine test.
- `cpu.log`: **33/33**, M2–12 × ranks 0–2, 1,774,080 output floats. `extract.py` takes actual stock and staged product code, including dispatch and stores, plus production EX8/emu helpers. `emu.hpp` substitutes checked buffer reads, CPU u24, serial barrier phases and reverse lane order for the observed XOR tree. Compared both bitwise to a raw GGUF oracle and separate packed scalar path. CPU up uses host tanh/quantization for shared test inputs, not a claim of device up parity. Explicit bounds cover nt1–4, both widths, last slots, 3 tiles, all lanes and inactive tail. `sanitizers.log`: ASan+UBSan M4 sample 6 ranks 0 and 2 pass. This does not execute ISA, verify waits or test the exchange prefix.
- `build` checks `sha256sum --quiet -c "$B/PROTECTED.sha256"` after each compiler/unbundler call; checks passed including after the separate sanitizer and runtime syntax builds. `checksums.sha256` pins this staging. All work and TMPDIR local.

## Reproduction (from this directory)

```bash
export TMPDIR=$PWD/tmp VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1
B=/srv/dev-bulk/builds/m5n/fast
model=(/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)
cap=../../../release/work/ten100.xSt4H2/blk10.bin
sha256sum --quiet -c checksums.sha256
# Optional offline rebuild/checks:
bash build && bash build off rowoff
python3 -B /srv/dev/projects/m5n-fast/tests/m5n_fast_emu/poll_check.py low.co rowlow.co
bash cpu-check
bash check-runtime
sha256sum --quiet -c "$B/PROTECTED.sha256"
```

**Owner-run simulator** (same standalone HIP module probe, A loaded first):

```bash
SUMMARY=$PWD/sim4.json /srv/dev/projects/irongate/sim/forecast ./probe sim "${model[0]}" "$cap" 4 6 0 plain
SUMMARY=$PWD/sim12.json /srv/dev/projects/irongate/sim/forecast ./probe sim "${model[0]}" "$cap" 12 6 2 row
```

**Owner-run card payload only**, inside the existing approved, verified one-card runner with `VJ_ALLOW_GPU=1` supplied by the runner. No queue wrapper here:

```bash
./probe screen "${model[0]}" "$cap" 4 6 0 plain
./probe screen "${model[0]}" "$cap" 4 4 0 plain
./probe screen "${model[0]}" "$cap" 8 3 1 plain
./probe screen "${model[0]}" "$cap" 10 0 0 row
./probe screen "${model[0]}" "$cap" 12 6 2 row
```

Arguments after capture: M, zero-based capture index, logical weight rank, plain|row. Source widths are `[10,16,20,30,10,20,30]`; M10 samples 0 and 4 are native, shorter requests use literal token prefixes of captured IDs, split z and zs, regrouped in expert order. No native M4 or M12 here. No assignments skipped. HIP paths run stock `up.co` on the real block-10 weights and captured inputs, then compare both down outputs to raw GGUF CPU math using those returned h/hsc. Only referenced bank records are uploaded at their original expert offsets. `d.m=0` skips peer groups; capacity and exit-only product groups are retained. This deliberately does **not** screen actual BAR0 overlap.

Card mode checks guards and every output after every arm, with distinct poison, four warmup pairs then 41 AB/BA alternating pairs. A 64 MiB vector global read sweep precedes each timed launch outside the HIP events (eviction pressure, not verified cache counters). Positive paired A−B favors B. Order statistics 14 and 28 form a nominal 97.25% sign interval for independent continuous pairs. Any bit/guard failure, tie or regression: DROP. A positive isolated screen still requires exact multi-rank mixed-grid verification and paired whole-step confirmation before promotion.
