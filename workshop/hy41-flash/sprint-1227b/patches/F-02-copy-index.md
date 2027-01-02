# F-02 host index / F-04 proof — offline only

`ee34b0b3` parent `f2f6a08e`, also applies independently to `bab54646` M3. `af4c1461` proof. No threshold, refresh, draft width or acceptance policy change. Enabled only for `@copy`, requested drafts, initial position >=60000 and >=64 remaining tokens. Use `VJ_HY41_COPY_INDEX=1`; unset or remove patch to roll back. Expected 250 µs per deep drafted round, not a measured model speed. Exact coordinator procedure in `../requests/F-copy.md`.

From `spf/src` at `ee34b0b3`, CPU only:

```bash
export O=$DEV_BULK/builds/hy41/s1227b/spf OPENBLAS_NUM_THREADS=1
export TMPDIR=$O/tmp
bash ../work/test.sh copy_index
../../heavy.sh clang++ -O1 -fsanitize=address,undefined -fno-omit-frame-pointer -std=c++20 -I. tests/test_hy41_copy_index.cpp -o "$O/copy-sanitize" && "$O/copy-sanitize"
python3 -B - <<'PY'
import numpy as np,os
for name in ['code','tool']:
    z=np.load('../../ffn/work/verify/accept-draft_'+name+'.npz')
    z['truth'][:,0].astype('<u4').tofile(os.environ['O']+'/'+name+'.i32')
PY
../../heavy.sh g++ -O1 -std=c++20 -I. ../work/copy_bench.cpp -o "$O/copy2"
for t in code tool; do "$O/copy2" "$O/$t.i32"; done
python3 -B ../work/agent.py
```

`copy2.log` alternates 5 baseline/4 indexed trials, median total includes construction/destruction. Uses concatenated first truth columns and synthetic distractors; the edit plants an earlier copy then changes every 39th token from offset 25. Copy-only jumps, no DFly. The separate `agent.py` splits discontiguous anchor runs and tests DFly width/acceptance without copy. Neither is measured GPU throughput.

PASS 99329 checks incl misses, overlap, long chains, growth; ASan/UBSan clean. Host object build as in `F-01-screen.md`, fresh folder `BUILD=copy2host` with link to screen module for combined checks, `COPY_TEST=1 VJ_HY41_COPY_INDEX=1 bash ../work/replay.sh "$BUILD"`. 96 generated per synthetic case, `copyoff` vs `copy2host` launch.0/.1/.2 byte-identical with index off/on and screen on: 492438 launches 3695040 address arguments. For M3 module-only host test create `copybaseline` with links to `copy2host/replay_all`, `../spd/live-candidate/mod` and `../spd/merge3/index_all.txt` under `$O`, run `VJ_HY41_COPY_INDEX=1 VJ_HY41_SCREEN_ROWS=0 COPY_TEST=1 MEM=5G ../../heavy.sh python3 -B ../work/replay.py "$O/copybaseline"`. PASS 490458 launches, 3685932 args, JUNK PASS. Initial `copyonly` refused missing symbol with forced screen; fixed wrapper, never count it as a pass. Four identical heuristic warnings on all 96-token runs: packed scalar card/tag at +56 of 3 site forms and +112 of split_pick2_list, ABI-checked `../../spa/work/ab-abi.cpp`, not addresses. No hardware run.
