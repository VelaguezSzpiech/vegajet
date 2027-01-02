# Offline D01 and D02 experiments

Run from the repository root with `VEGAJET_HY41_PIN` pointing to the thermal90 pack and `OUT` an absolute, existing bulk scratch directory. `HY41_PROJECT` defaults to `$DEV_PROJECTS/hy41-flash` and supplies the historical benchmark source and two truth files. Requires GNU patch, CMake, GCC 13, Clang 18, Python/NumPy, libdrm headers and x86-64 Linux. The CPU kernel emulator uses threads and user-space fibers, not a device runtime.

```bash
set -euo pipefail
h=$PWD/tools/hy41
: "${OUT:?absolute scratch directory}"
bash "$h/decode/apply.sh" D01 "$OUT/host"
(cd "$OUT/host/src" && bash "$h/compile_host.sh" "$OUT/host/build")
bash "$h/decode/prove.sh" "$OUT/host"
bash "$h/decode/apply.sh" D02 "$OUT/D02"
(cd "$OUT/D02/src" && TMPDIR="$OUT/D02" g++ -std=c++20 -O1 -I. -Iinclude \
  -I/usr/include/libdrm -DHY41_WITH_PROMPT -c tools/hy41_engine.cpp -o ../engine.o)
bash "$h/decode/prove.sh" "$OUT/D02"
```

Each application requires a **new** directory. A failed tree is not reusable. Only the pinned source archive and one pinned patch are accepted. `apply.sh` runs the sibling heat patch first and checks the heated files, including a byte comparison after reversing only the D01 rows hunk into scratch. It never installs anything. No launcher, modules, watcher or runtime manifest are produced. Do not execute the host. For a repeat use a fresh output directory and record the sibling heat/header/compiler script revisions too. Results are in each `proofs/proof.log`.

* **D01** changes only host copy lookup and its test. Unset is stock. Only literal `VJ_HY41_COPY_INDEX=1` opts in at initial position ≥60000 with ≥64 positions left, inside speculative copy admission. No screen patch. The index must die at the end of each generation: it cannot detect edits, rewinds or branch changes. The host appends accepted IDs only; rejected proposals stay in `toks`. `check_copy.py` takes the actual admission and dispatch fragments into a sanitizer test with a counted lookup. This is not a full serve replay. The code/tool benchmark alternates five scans and four indexed runs, including construction and destruction, on synthetic prefixes with recorded continuation IDs. It does not model DFly, early cancellation, first chunk, GPU overlap or commit time.
* **D02** is an independent proof tree. Only literal `VJ_HY41_SCREEN_ROWS=1` selects screening starting at position 655360. No extension of the short direct path. `extend_screen.py` adds the missing 655361 dispatch case and an independent FP32 top-k check plus a comparison of all output cells and survivor counts with the same patched TU's unsplit scan. The kernel fixture deliberately exercises screening even below cutoff; the plan test checks actual selection. Each rank runs in isolation with local memory standing in for peers. No real peer synchronization, final merge, actual history or token parity is established. Never pair this host with stock modules: the matching stripe module and its independent gates are required even for a controlled comparison.

Rollback is to discard the scratch candidate and keep the unchanged stock build. Neither patch is applied by the normal build. No hardware, thermal clearance, deployment or speed certification follows from these checks.
