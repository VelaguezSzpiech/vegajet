# Simfix report — barrier wake on wave exit

Folder: `/srv/dev/projects/qwen4-race/lanes/simfix`. Only files in this folder were changed/created;
`old/` is untouched (`old/emu.so` sha256 still `79a776ff...ecf2`). No GPU, gpuq, `/dev/kfd`, commits or downloads.
All builds/runs used `nice -n19`, CPU only, `SIM_MEM_GB=6`.

## 1. Change (`new/emu.cpp` `play()`)

`diff -u old/emu.cpp new/emu.cpp`:

```diff
--- old/emu.cpp	2026-12-26 01:43:32.010521881 +0100
+++ new/emu.cpp	2026-12-26 01:47:24.963503108 +0100
@@ -6,6 +6,7 @@
 #include <cmath>
 #include <cstdint>
 #include <cstdio>
+#include <cstdlib>
 #include <cstring>
 #include <functional>
 #include <array>
@@ -461,7 +462,7 @@
     while (!q.empty() || [&] { if (loose) return false; for (auto& m : meet) for (auto& z : m.second.wait) q.push({now_, z.second}); loose = true; return !q.empty(); }()) {
         if (gone) return false;
         const auto [t, id] = q.top(); now_ = t; q.pop(); Tw& x = w[id]; Cu& c = cu[x.cu]; const Trace& tr = *x.tr;
-        if (x.pc >= tr.ev.size()) { double e = t; for (double v : x.vm) e = std::max(e, v); end = std::max(end, e); --c.load[x.simd]; if (!--gs[x.group].left) { c.ldsb -= lds; g.drop(x.group); place(e); } x.vm = {}; x.lg = {}; continue; }
+        if (x.pc >= tr.ev.size()) { double e = t; for (double v : x.vm) e = std::max(e, v); end = std::max(end, e); --c.load[x.simd]; Gs& s = gs[x.group]; if (!--s.left) { c.ldsb -= lds; g.drop(x.group); place(e); } else if (s.parked.size() == s.left) { for (u32 i : s.parked) q.push({std::max(s.t, e) + 8, i}); s.parked.clear(); s.t = 0; } x.vm = {}; x.lg = {}; continue; }
         const Ev z = tr.ev[x.pc]; const bool row = z.n & ROW; const Ev e = row ? Ev{z.op + x.sub, 0, 0} : Ev{z.op, z.at, z.n & ~SYNC}; const bool sync = !row && z.n & SYNC; const Op& o = P.ops[e.op]; auto step1 = [&] { if (row && ++x.sub < (z.n & ~ROW)) return; x.sub = 0; ++x.pc; }; double nxt = t + 4;
         if (!ic[x.cu / 3].hit(u64(o.pc) >> 6)) { q.push({t + p.fetch, id}); continue; }
         switch (o.unit) {
@@ -490,6 +491,13 @@
         step1(); R.instr += 1; q.push({nxt, id});
     }
     if (tlf) fclose(tlf);
+    if (gone) return false;
+    u32 unplaced = 0, parked_g = 0, parked_w = 0, live = 0;
+    for (u32 i = 0; i < G; ++i) { if (i >= next) ++unplaced; if (!gs[i].parked.empty()) { ++parked_g; parked_w += u32(gs[i].parked.size()); } if (gs[i].left) ++live; }
+    if (unplaced || parked_g || live) {
+        std::fprintf(stderr, "play: timing ended with %u of %u groups never placed, %u groups still live and %u groups holding %u parked waves\n", unplaced, G, live, parked_g, parked_w);
+        std::fflush(stderr); std::abort();
+    }
     R.us = p.launch + end / p.clock; R.start_us = disp / p.clock; R.waves_simd = per; R.at_once = lds ? std::min<double>(per * 4 / nw, 65536 / lds) : per * 4 / nw; return true;
 }
 // ---- interface for isa.py / card.py ----
```

**End-time choice:** `e` (instruction end `t` with outstanding memory completion times `x.vm`) is used because `e` is
when the ending wave actually retires and releases its resources—the same time passed to `end` and `place(e)`—while `t`
could wake barrier waves before the ending wave's in-flight memory has completed.

The hard check at the end of `play()` refuses to return a time and aborts with an explicit stderr message if any group
was never placed, still has `left` waves alive, or still holds parked waves. `if (gone) return false;` also prevents a
feed failure during placement from falling through to a time. No debug print or environment-variable switch was copied
from `../mix/work/exit.patch`.

## 2. Audit for the same mistake

Checked:

- `play()` `U_BARRIER`: arrival path still wakes when `s.parked.size() == s.left`, clears `parked`/`t`; now the
  wave-exit path performs the same check after `--s.left` when `s.left > 0`.
- `play()` wave-exit path: fixed; uses `std::max(s.t, e) + 8`, then clears `parked` and `s.t = 0`. When the last wave
  ends (`left == 0`), the group is dropped and the next group is placed with `place(e)` as before; the `else if` avoids
  waking a nonexistent parked set on group completion.
- `play()` `meet`: counts cross-group synchronous writes (`m.n`, `m.land`), not surviving waves. It is independent of
  `left`; writers record `++m.n` when the write executes, waiters are woken when `z.first <= m.n` at
  `std::max(t, m.land)`, and the queue-drain `loose` fallback releases any unmet waiters. A wave exit does not reduce a
  required write count, so no analogous exit check is missing.
- `play()` `place`: initializes `gs[next].left = nw` and enqueues all waves; only called at start and after a group's
  last wave ends. It does not park/wake waves, and `gone` catches a failed `g.get()`. No missing wake check.
- `play()` `gone`: set when the trace feed returns null; top of loop returned false, and the added post-loop check
  closes the case where the queue drained before another loop iteration.
- `emu_run()` lookahead bound: `ahead = room + 8 * threads`; `may()` throttles the functional producer when
  `next >= taken + ahead`, and `taken` advances when `play()` calls `g.get(k)`. This is not a barrier wake rule; the old
  simulator stalled because stuck groups stopped `play()` from requesting group 121, leaving 120 + 144 = 264 < 272
  groups reachable. With the fixed exit wake, groups finish, `place()` requests more groups, and `taken` advances; new
  completed M30 T8 (272 down groups, 256 up groups) without hanging. No change was needed here.
- `Group::turn()` functional barrier (bits): already checks `if (left && wait == left)` after decrementing `left` on
  finished waves each sweep; correct and not changed.
- `new/timing.py` (separate Python timing model, not used by `emu.so`): checked its wave-exit block already has
  `elif L['wait'] and len(L['wait']) == L['left']`; no missing exit check there and it was left unchanged.

## 3. Build

Build flags copied from `new/card.py` `build()` (and updated emu.so mtime so card.py does not rebuild old):

```bash
nice -n19 g++ -O3 -march=native -fno-math-errno -ffp-contract=off -shared -fPIC -std=c++20 \
  -o new/emu.so.new new/emu.cpp -lpthread && mv new/emu.so.new new/emu.so
```

Result: `BUILD_RC=0`; `new/emu.so` created (275568 bytes).

## 4a. Early-exit barrier test

Added:

- `new/tests/barrier_early.hip` — 3 waves (block 192): waves 0/1 hit `__syncthreads()` then run a post-barrier loop;
  wave 2 exits early. Mode 0: wave 2 exits before waves 0/1 park (waves 0/1 delay before barrier). Mode 1: waves 0/1
  park immediately and wave 2 exits after them.
- `new/tests/test_barrier_early.py` — verifies all waves wrote and that mode 1 retains the post-barrier epilogue time.
- `new/tests/barrier_early.hsaco` — compiled with:
  `nice -n19 hipcc -O3 --offload-arch=gfx906 --cuda-device-only --no-gpu-bundle-output -o new/tests/barrier_early.hsaco new/tests/barrier_early.hip` (`COMPILE_RC=0`).

Command and result (new):

```bash
TMPDIR=/tmp/opencode SIM_MEM_GB=6 SIM_WORKERS=3 timeout 120 nice -n19 python3 -B new/tests/test_barrier_early.py
```
```
exit_before_park 277.770 us, exit_after_park 277.959 us
PASS all three waves wrote their results
PASS early exit after parking keeps the epilogue (277.959 >= 0.6 * 277.770)
ALL PASS
NEW_RC=0
```

Command and result (old, expected failure):

```bash
TMPDIR=/tmp/opencode SIM_MEM_GB=6 SIM_WORKERS=3 SIM_DIR=$PWD/old timeout 120 nice -n19 python3 -B new/tests/test_barrier_early.py
```
```
exit_before_park 277.770 us, exit_after_park 41.249 us
PASS all three waves wrote their results
FAIL early exit after parking keeps the epilogue (41.249 >= 0.6 * 277.770)
1 FAIL
OLD_RC=1
```

## 4b. Kernels without early exits: exact same times

Command (run for `new` then `old` via `workmix/same_times.py`, launching values kernels `flags`, `rtn`, `meet`
with 1/5/240 groups, all waves reaching barrier/no early wave exit):

```bash
TMPDIR=/tmp/opencode SIM_MEM_GB=6 SIM_WORKERS=1 SIM_NOPAUSE=1 PYTHONDONTWRITEBYTECODE=1 \
  timeout 120 nice -n19 python3 -B workmix/same_times.py new > workmix/same_new.json
TMPDIR=/tmp/opencode SIM_MEM_GB=6 SIM_WORKERS=1 SIM_NOPAUSE=1 PYTHONDONTWRITEBYTECODE=1 \
  timeout 120 nice -n19 python3 -B workmix/same_times.py old > workmix/same_old.json
```

Result: `exact equal: True` for all five timings, bit-for-bit equal JSON:

```
flags   2.1832080607315385   old 2.1832080607315385   equal
meet1   2.116147246376811    old 2.116147246376811    equal
meet5   2.4843018357487914   old 2.4843018357487914   equal
meet240 3.2016428985507286   old 3.2016428985507286   equal
rtn     10.594060234644557   old 10.594060234644557   equal
```

## 4c. Values and bounds tests

```bash
TMPDIR=/tmp/opencode SIM_MEM_GB=6 SIM_WORKERS=3 SIM_NOPAUSE=1 PYTHONDONTWRITEBYTECODE=1 \
  timeout 300 nice -n19 python3 -B test_values.py
```
(ran in `new/tests`; full log `workmix/test_values_new.log`)
Result: all checks `PASS`, final line `ALL PASS`, `VALUES_RC=0` (10.3 s wall), including flags, DPP, local atomics,
meet 1/5/240/700 groups, deadlock detection, and late-load `s_waitcnt` checks.

```bash
TMPDIR=/tmp/opencode SIM_MEM_GB=6 timeout 180 nice -n19 bash bounds.sh
```
(ran in `new/tests`; log `workmix/bounds_new.log`)
```
PASS exact buffer: no word
PASS one word written behind the end: warning
PASS three words read behind the end: warning
PASS next page: failure
PASS host copy one word too long: warning
PASS host copy into the next page: stop
BOUNDS_RC=0
```

## 4d. Mixer pair (M30 / M16, T8 no hang)

Compiled `forecast_hc` inside this folder from read-only `../mix/src/swarm-probe/mix_hc.cpp` with the
`control.sh`/`hc.sh` flags:

```bash
mkdir -p workmix/tmp workmix/cache
TMPDIR=$PWD/workmix/tmp XDG_CACHE_HOME=$PWD/workmix/cache nice -n19 \
  /srv/dev/opt/therock-7.12/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off \
  -I/srv/dev/projects/qwen4-race/lanes/mix/src -x hip -Wno-unused-value -std=c++20 \
  /srv/dev/projects/qwen4-race/lanes/mix/src/swarm-probe/mix_hc.cpp \
  -o workmix/forecast_hc -Wl,-rpath,/srv/dev/opt/therock-7.12/lib
```
Result: `HIPCC_RC=0`.

New simulator, direct full M=30 run (with trace capture `SIM_TRACES=$PWD/workmix/traces30`):

```bash
TMPDIR=/tmp/opencode SIM_MEM_GB=6 SIM_WORKERS=3 SIM_NOPAUSE=1 PYTHONDONTWRITEBYTECODE=1 \
  SIM_TRACES=$PWD/workmix/traces30 timeout 240 nice -n19 python3 -B new/record.py -- workmix/forecast_hc 30
```
```
M=30 T=8 bitEq 1
M=30 T=10 bitEq 1
M=30 T=12 bitEq 1
M=30 T=15 bitEq 1
PASS
```
New forecast table (saved `workmix/new_m30t.err`):
```
vj_q4_mix_up15            128  1  25.48
vj_q4_mix_down15          136  1  22.51
vj_q4_hc_up_rows12        192  1  20.26
vj_q4_hc_up_rows10        192  1  19.13
vj_q4_hc_down_quarter12   204  1  19.08
vj_q4_hc_up_rows8         256  1  18.33
vj_q4_hc_down_quarter10   204  1  17.74
vj_q4_hc_down_quarter8    272  1  17.55
```
No hang at T8: all launches completed and PASS. (A second direct M30 run before trace capture gave 17.82/19.13 for
down10/up10 and also PASS; small run-to-run shape differences are from the kernel probe, still ~17.7/19.1.)

Replay of the identical captured complete M30 traces using new and old `card.Stored` (`workmix/replay.py`):

```bash
TMPDIR=/tmp/opencode SIM_MEM_GB=6 SIM_WORKERS=3 SIM_NOPAUSE=1 PYTHONDONTWRITEBYTECODE=1 \
  timeout 120 nice -n19 python3 -B workmix/replay.py new workmix/traces30
TMPDIR=/tmp/opencode SIM_MEM_GB=6 SIM_WORKERS=3 SIM_NOPAUSE=1 PYTHONDONTWRITEBYTECODE=1 \
  timeout 120 nice -n19 python3 -B workmix/replay.py old workmix/traces30
```
```
trace                              new       old
0000-vj_q4_hc_down_quarter8        17.555    9.041
0001-vj_q4_hc_up_rows8             18.333    9.459
0002-vj_q4_hc_down_quarter10       17.741   10.306
0003-vj_q4_hc_up_rows10            19.126   11.318
0004-vj_q4_hc_down_quarter12       19.084   11.452
0005-vj_q4_hc_up_rows12            20.260   12.149
0006-vj_q4_mix_down15              22.509    9.061
0007-vj_q4_mix_up15                25.476    9.127
```
This matches the required pair: new 17.7 / 19.1 us vs old 10.3 / 11.3 us (down10 / up10). New M16 direct run also
completed T8..T15 `bitEq 1` + `PASS` (down8/up8 11.73/12.77, down10/up10 13.80/15.37). Old M16 direct completed
(no T8 hang; lower values 8.84/9.89 for down8/up8). Old M30 direct was not run because of its documented T8
lookahead stall; old M30 numbers above are the replay of the same captured traces (as in `control.sh`/`BARRIER.md`).

## 4e. Measured cases (`cases.py`, `judge_model.py`)

All 243 cases loadable by `cases.load()` were replayed under new and old from the same `/srv/dev-bulk/irongate/traces`
files using `workmix/compare_cases.py` (3 worker threads, one process):

```bash
TMPDIR=/tmp/opencode SIM_MEM_GB=6 SIM_WORKERS=3 SIM_NOPAUSE=1 PYTHONDONTWRITEBYTECODE=1 \
  timeout 900 nice -n19 python3 -B workmix/compare_cases.py new workmix/cases_new.json
TMPDIR=/tmp/opencode SIM_MEM_GB=6 SIM_WORKERS=3 SIM_NOPAUSE=1 PYTHONDONTWRITEBYTECODE=1 \
  timeout 900 nice -n19 python3 -B workmix/compare_cases.py old workmix/cases_old.json
```
Results: new `243 cases 248 files 35.8 s` (`RC=0`); old `243 cases 248 files 50.8 s` (`RC=0`).

Mean absolute relative error over all 243 cases:

| | old | new |
|---|---:|---:|
| all 243 cases mean abs error | 6.943 % | 6.943 % |
| all 243 bias | -2.175 % | -2.175 % |
| all 243 worst | 69.07 % | 69.07 % |
| 223 real kernels mean abs error | 7.205 % | 7.205 % |
| 20 op cases mean abs error | 4.016 % | 4.016 % |
| exact unchanged timings | — | 243 / 243 |

`judge_model.py` run in `old/` and `new/` (`workmix/judge_old.log`, `workmix/judge_new.log`) gave identical output:
`kernels 7.21 % (bias -2.20, worst 69)  single instructions 4.02  half A 7.52  half B 7.50`;
`diff -u judge_old.log judge_new.log` was empty.

**Cases changing by more than 1 %: none (0 of 243).** All 243 runnable measured cases have exactly equal old/new
forecast times; they do not exercise the early-wave-exit barrier pattern (the mixer kernels do, and show large changes
above).

## 5. Failures / not run

- `test_barrier_early.py` fails on `old` by design (`exit_after_park 41.249` vs `277.770`, epilogue lost); passes on `new`.
- Old mixer M30 direct run was not attempted (known T8 hang); old M30 pair numbers came from replaying complete
  traces, matching `control.log` (`10.306`, `11.318`).
- 78 of 321 rows in `/srv/dev-bulk/irongate/cases.tsv` were skipped by `cases.load()` because their trace files are
  absent here (e.g. `ops2/*.trc`); 243 rows were run, old and new identical.
- The end-of-`play()` hard abort check was compiled and did not trigger in any normal/test run; it was not fault-injected
  with a deliberately corrupted trace.
- No card/gpuq measurements were run (CPU-only limits respected). No failures in builds, values, bounds, mixer new runs,
  or case replays.
