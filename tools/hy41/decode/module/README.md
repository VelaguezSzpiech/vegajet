# D02 — offline F-screen module for thermal90

This is a new, optional build path. Nothing here is sourced by the regular build. From the repository root, set `VEGAJET_HY41_PIN` to the immutable `bab54646-thermal90` pack, `HY41_PROJECT` to the HY41 campaign project, `ROCM_PATH` to ROCm 6.4.1 and `OUT` to a **new absolute directory** on the bulk build drive. `AUDIT` is the earlier `audit_decode/D02` directory. Use the same local toolchain as the sibling decode proofs, plus ROCm 6.4.1, PyYAML/MessagePack, the HY41 gate tree and its original `spf` proof checkout. No network, launcher, engine execution, device or queue is needed.

```bash
set -euo pipefail
export VEGAJET_HY41_PIN HY41_PROJECT ROCM_PATH
m=$PWD/tools/hy41/decode/module
taskset -c 0-8,12-20 bash "$m/build.sh" "$OUT"
(cd "$OUT"; taskset -c 0-8,12-20 python3 -B "$m/rollback.py" "$AUDIT"; sha256sum -c --quiet outputs.sha256)
```

A failed directory is not reusable. The `heavy.sh` slots cover the HIP builds, gate and host compilation and CPU emulation. `build.log` records compiler warnings and expected negative failures. `inputs.sha256`, `heat.sha256` and `outputs.sha256` identify the run. The heat patch tracks the current sibling header; compare its hash before interpreting host differences. No new heat policy is supplied here.

## Which file is the candidate?

* `stock-build/vj_hy41_stripe_index.hsaco` must reproduce the installed control exactly. Its seven symbols include the native scan.
* `src-build/vj_hy41_stripe_index.hsaco` must reproduce the original F-01 nine-entry object exactly. This is a **reference only**. Even with the switch off it changes scan ISA. Its whole `.text` exceeds the static compiler contract, as does stock's; its scan adds an LGKM wait. Do not replace stock or combine this object with the add-on.
* **`vj_hy41_d02.hsaco`** is a separately compiled, two-entry companion. `addon.py` selects the shared helpers, query-defined macros, complete refinement body, prepared entry and producer from the SHA-locked source. Line ranges are specific to this revision. No ISA editing or repacking. `verify.py` requires both function byte hashes and decoded resource/ABI metrics to match F-01, checks the entire pinned module inventory, and rejects other output hashes. If the source or toolchain changes, reassess, don't update the expected hashes blindly.

The host source is the thermal-patched extraction plus the sibling D02 patch, **not D01**, then `opt-in.patch` applied only to `host/hy41_engine.cpp`. `src` retains the source used by the sibling proofs. The generated engine object is for compile checking only. In a future separately approved private build the loader expects the companion at `mod/d02/vj_hy41_d02.hsaco`, outside the automatic top-level scan. Preserve every pinned module at its original path. Only literal `VJ_HY41_SCREEN_ROWS=1` in the engine child and far context requests this file, through the existing guarded load path. Missing or refused load is fatal. The switch is cached by the plan code: change only across fresh processes. First position ≥655360, M1–4, one producer then one refinement per row, unchanged direct cap. Do not point the unpatched engine at the add-on. No staging, manifest signing, launcher edits or runtime admission are implemented by this procedure.

Rollback: discard the isolated candidate, unset `VJ_HY41_SCREEN_ROWS`, retain the entire pinned host, launcher, manifests and module set. `rollback.py` tests the real loader selection fragment and reverses the source changes in a new scratch subset only. A switch-off test is not a substitute for restoring the complete control.

## Evidence and boundaries

`*.elf`, `*.isa`, `*.registers`, `hazards.log` and the snapshot JSONs cover architecture, linked descriptors, allocation, instruction coverage and static hazards. Hazard flow counts can include inter-symbol padding; use the symbol sizes for code limits. `shapes.json` and `packets-*.txt` decode actual `rows_merge` packets for synthetic single-site lists. The contracts use work items, not workgroups. `*.result.json` are explicit static postconditions only, not a proof of speed, dynamic dispatch, or safety. `historical/` rechecks 47190ac1 and the original lane's evidence; it does not bind that forecast to this new packaging.

`proofs/proof.log` covers bounds, dispatch and exhaustive FP32 selection. `control.py` separately compiles the untouched stock source and the actual add-on source with the CPU HIP emulator, feeding the same deterministic fixture. `*.cells` preserve every survivor count, score bit, pool, checksum, guard and local/peer buffer. Each rank is synthetic and independent. This is not execution of the ELF instructions. No KFD (including stand-ins), fresh ISA simulation, synchronized peer transfer, merged global lists, serving replay, token/logit parity, measured throughput, watchdog validation or release clearance. Historical estimates cannot authorize a run.
