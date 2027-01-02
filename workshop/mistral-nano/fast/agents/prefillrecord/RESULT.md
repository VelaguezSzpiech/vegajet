# Historical Nano 64-Row Prefill Memory Error — Offline Evidence Report

**Scope & Constraints:** Strictly offline (`VJ_ALLOW_GPU=0`), CPU/local files only. No compilation, no new code, no model files, no GPU/`gpuq`/device access, no subagents, no network, no edits outside `/srv/dev-bulk/builds/m5n/fast/agents/prefillrecord`.

---

## Executive Classification

- **What the actual recorded evidence shows:** **Hardware ECC/RAS errors in the GFX SRAM block** on GPU `<pci-45>` (physical card 1, PCI ID `1002:66a1`, PCIe 8.0 GT/s x8 link): **51 correctable (`SEC`/`ce`) and 30 uncorrectable (`DED`/`ue`) errors** across `TCP_*` and `TD_*` GFX subblocks (`gfx_err_count`).
- **Not observed in the `00:45:36` event:**
  - **No HSA invalid-address error** or VM/`[gfxhub0] no-retry page fault` at `00:45:36`.
  - **No UMC/HBM2 (`umc_err_count`) error** logged at `00:45:36` (GPUQ `broker.py` only prints generic `ValueError: missing or nonzero UE/DE` for any RAS block failure).
  - **No direct evidence of a software scratch/layout fault** in the `00:45:36` logs, **however** the kernel/runtime cause of the GFX/TCP SRAM ECC errors remains **unknown / unproven** from offline records alone.
- **Note on the two distinct `mtp-prefill` failures on 2026-12-22:**
  1. `00:37:12 CET` (`t2.log`): **Queue preemption hang** during `chunk 1` (`vj_m5n_engine`, caused by compaction / userptr eviction stack trace). Notably, `t2.sh`'s later `chunk 64` step **completed** (`prefill_ms: 706.421`) using the **pre-GEMM** build (before `80313c54` added `vj_prefill_gemm_q8_64x64_kernel`).
  2. `00:45:36 CET` (`t3.log`): **GFX/TCP SRAM ECC errors** (`ue: 30, ce: 51`) on `<pci-45>` during `t3.sh`'s `chunk 64` step on the `engine-build` rebuilt at `00:43:16 CET` from commit `80313c54` (first run with `vj_prefill_gemm_q8_64x64_kernel`).

---

## Primary Evidence Inventory (with Exact Paths & Lines)

| Source | Path | Lines / Timestamp | Provenance |
|---|---|---|---|
| **Kernel RAS log (primary)** | `/var/log/kern.log.1` | L7459–L7487 (`2026-12-22T00:45:36.838992+01:00`–`.849542+01:00`) | Direct Linux `amdgpu` kernel log (boot `-6`) |
| **TRIPPED latch archive (primary)** | `$HOME/local-ai/run/TRIPPED.cleared-20261222-005116-owner` | L1 (mtime `2026-12-22 00:45:37.887712445 +0100`, epoch `1797896738` = `2026-12-22 00:45:38+01:00` / `2026-12-21 23:45:38+00:00`) | Exact latch file written by guard, renamed with owner approval |
| **Original run script** | `/srv/dev-bulk/builds/m5n/mtp-prefill/work/t3.sh` | L1–L8 | Exact shell script executed in `t3` job |
| **Original run log** | `/srv/dev-bulk/builds/m5n/mtp-prefill/work/t3.log` | L1–L26 (mtime `2026-12-22 00:45:36.896774201 +0100`) | Stdout/stderr of `t3.sh` |
| **Prior run script/log (control context)** | `/srv/dev-bulk/builds/m5n/mtp-prefill/work/t2.sh`, `t2.log` | `t2.log` L1–L48 (mtime `2026-12-22 00:38:24.336614615 +0100`) | Pre-GEMM `chunk 1` hang (`00:37:12`) and completed `chunk 64` (`706.421 ms`) |
| **Systemd/GPUQ journal (boot `-6`)** | `journalctl -b -6` | `2026-12-22 00:44:22`–`00:48:00 CET` | Job start/stop, `broker.py` traceback, guard trip loop |
| **Post-reboot journal (boot `-5`)** | `journalctl -b -5` | `2026-12-22 00:48:47`–`00:52:20 CET` | RAS re-init, `TRIPPED` move (`00:51:16`), `gpuq-isolation` PASS (`00:52:00`) |
| **Lane notes** | `/srv/dev-bulk/builds/m5n/mtp-prefill/work/NOTES.md` | L11–L15 | Contemporary `00:47` note recording `t3.sh` hold & `t2.log` hang |
| **Shared coordinator handoff** | `/srv/dev-bulk/builds/m5n/COMMON.md` | L103–L110, L117–L118, L212–L214 | `UPDATE 6`, `UPDATE 7`, `UPDATE 9`, `UPDATE 23` |
| **Worker rules** | `/srv/dev-bulk/builds/m5n/common_tail.txt` | L18 | Explicit chunk-64 / `64x64` GEMM ban |
| **Independent CPU audit** | `/srv/dev-bulk/builds/m5n/wins/work/audit/AUDIT.md` | L35, L88 | Notes chunk 64 only ran once (ending in ECC errors) and cites `<pci-45>` history |
| **Git commit introducing `64x64` kernel** | `/srv/dev-bulk/builds/m5n/mtp-prefill/src` | commit `80313c548168c353cb554b2cabb348d78a332942` (`2026-12-22 00:46:00 +0100`) | Commit message corroborates `chunk 64` failed during `00:45:36` RAS UE |
| **Built binary/kernel timestamps** | `/srv/dev-bulk/builds/m5n/mtp-prefill/work/engine-build/vj_prefill_gemm_q8.co` | mtime `2026-12-22 00:43:16.052151272 +0100` | Confirms `vj_prefill_gemm_q8` was built ~1 min before `t3` job started (`00:44:22`) |
| **Hard limit in release/fast engine** | `/srv/dev-bulk/builds/m5n/release/src/tools/m5n/vj_m5n_engine.cpp` | L389 | `constexpr uint32_t kMaxChunk = 32;` (from merge commit `c74d7e409`, `2026-12-22 05:00:50 +0100`) |
| **Hard limit in `m5n-fast` source** | `/srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp` | L410, L2800, L4249, L4324 | `kMaxChunk = 32`, CLI refuses `c < 1 || c > 32` |
| **Release handoff & swarm docs** | `/srv/dev-bulk/builds/m5n/release/src/tools/m5n/HANDOFF.md` | L159, L174 | Prohibits raising physical prefill limit above 32 |
| **Build-root handoff** | `/srv/dev-bulk/builds/m5n/HANDOFF.md` | L137 | "Never prefill chunk 64 or more." |
| **Swarm guide** | `/srv/dev-bulk/builds/m5n/release/src/tools/m5n/SWARM.md` | L158 | "Do not change clocks, guards or prefill widths." |
| **Fast requirements & handoff** | `/srv/dev-bulk/builds/m5n/fast/REQUIREMENTS.md` | L1 | `Max prefill 32.` |
| **GPUQ policy** | `/etc/workstation/GPUQ.md` | L1–L72 | Card policy, fault guard, UE/DE must remain zero |
| **64x64 kernel source (read-only)** | `/srv/dev-bulk/builds/m5n/mtp-prefill/src/ops/kernels/vj_prefill_gemm_q8.hip` | L1–L329 (esp. L154 `oob = 0x7fffffffu`, L303–L307) | Exact source for `vj_prefill_gemm_q8_64x64_kernel` |

**Inaccessible logs:** `/var/lib/gpuq` and `/var/lib/gpuq/recover.log` returned `Permission denied` as ordinary user `user`.

---

## Hardware IDs, Kernel Config & Job Metadata

- **Affected GPU:** PCI BDF `<pci-45>` (GPUQ physical card index `1`), vendor/device `[1002:66a1]` (AMD Instinct MI50 32 GB, `gfx906`), class `0x038000`.
- **Link topology (`/var/log/kern.log.1:702`, `journalctl -b -5`):** `63.008 Gb/s available PCIe bandwidth, limited by 8.0 GT/s PCIe x8 link at <pci-40>`.
- **Kernel & boot flags (`journalctl -b -5`, boot `-6` identical cmdline in `AUDIT.md:72`):** Linux `7.0.0-44-generic #44~24.04.1-Ubuntu`, `iommu=pt amdgpu.ppfeaturemask=0xfffffffb amdgpu.runpm=0 amdgpu.vm_fragment_size=9 amdgpu.cwsr_enable=0`.
- **RAS initialization (post-reboot `journalctl -b -5`, `2026-12-22 00:48:51–00:48:53`):** All three MI50s (`<pci-0c>`, `<pci-45>`, `<pci-48>`) reported `MEM ECC is active`, `SRAM ECC is active`, `RAS INFO: ras initialized successfully, hardware ability[e7f7f] ras_mask[e7f7f]`.
- **Failing GPUQ job (`journalctl -b -6`):**
  - Unit: `gpuq-job-2-0908ded3783d4659871dd7185e39ee05.service`
  - Command: `/usr/bin/python3 -I /usr/local/libexec/gpuq/worker.py 0908ded3783d4659871dd7185e39ee05 1 120 managed` (card `1` = `<pci-45>`, `max_sec=120`)
  - Started: `2026-12-22 00:44:22 CET`
  - Stopped: `2026-12-22 00:45:36 CET` (`Consumed 2min 3.030s CPU time, 2.6G memory peak`)
- **Concurrent unrelated GPUQ job (on card `0`, different GPU):**
  - Unit: `gpuq-job-1-6a2e035d709d4aeb9c42b9f886b7dfcf.service` (card `0`, `max_sec=1750`, started `00:23:50 CET`, stopped `00:45:36–00:45:38 CET`, `33.5G memory peak`).
- **Workload (`t3.sh` L3–L7, `t3.log` L1–L26):**
  - `vj_m5n_engine --gguf synth6m.gguf --kernels engine-build --layers 6` (all 3 TP ranks simulated on single card `device 0` = physical `<pci-45>`, 6-block synthetic model, `p512.jsonl` 512-token prompt).
  - Steps completed in `t3.log` before failure: `chunk8 dump` (`--chunk 32`), `spec draft-test` (`--chunk 16`, PASS), `chunk 16` (`377.097 ms`), `chunk 32` (`262.439 ms`).
  - Failing step (`t3.log` L22–L26): `== chunk 64` allocated `3.00 GiB / 3.00 GiB / 2.96 GiB` across the 3 ranks on card `<pci-45>`, then disconnected (`gpuq: disconnected; check gpuq status before retrying`). `--profile chunk 64` (`t3.sh` L8) was never reached.

---

## Exact Error Counters (`/var/log/kern.log.1:7459-7487`)

All lines logged on `2026-12-22T00:45:36+01:00` for `amdgpu <pci-45>`:

| GFX Instance | SubBlock | SEC (Correctable) | DED (Uncorrectable) |
|---|---|---:|---:|
| `Instance[3][0]` | `TCP_CACHE_RAM` | 3 | 3 |
| `Instance[3][0]` | `TCP_LFIFO_RAM` | 3 | 3 |
| `Instance[3][0]` | `TCP_CMD_FIFO` | 3 | — |
| `Instance[3][0]` | `TCP_VM_FIFO` | 3 | — |
| `Instance[3][0]` | `TCP_DB_RAM` | 3 | — |
| `Instance[3][0]` | `TCP_UTCL1_LFIFO0` | 3 | 3 |
| `Instance[3][0]` | `TCP_UTCL1_LFIFO1` | 3 | 3 |
| `Instance[3][10]` | `TCP_CACHE_RAM` | 3 | 3 |
| `Instance[3][10]` | `TCP_LFIFO_RAM` | 3 | 3 |
| `Instance[3][10]` | `TCP_CMD_FIFO` | 3 | — |
| `Instance[3][10]` | `TCP_VM_FIFO` | 3 | — |
| `Instance[3][10]` | `TCP_DB_RAM` | 3 | — |
| `Instance[3][10]` | `TCP_UTCL1_LFIFO0` | 3 | 3 |
| `Instance[3][10]` | `TCP_UTCL1_LFIFO1` | 3 | 3 |
| `Instance[3][11]` | `TD_SS_FIFO_LO` | 3 | 3 |
| `Instance[3][11]` | `TD_SS_FIFO_HI` | 3 | 3 |
| `Instance[3][11]` | `TD_CS_FIFO` | 3 | — |
| **Summary (L7486–L7487)** | **`gfx` block** | **51** | **30** |

Check: `17 × 3 = 51` SEC (`ce`); `10 × 3 = 30` DED (`ue`). Every single subblock counter reported exactly `3`.

Exact summary lines:
- `/var/log/kern.log.1:7486`: `amdgpu <pci-45>: 51 correctable hardware errors detected in gfx block`
- `/var/log/kern.log.1:7487`: `amdgpu <pci-45>: 30 uncorrectable hardware errors detected in gfx block`
- `$HOME/local-ai/run/TRIPPED.cleared-20261222-005116-owner:1`: `1797896738 [<pci-45>] gfx_err_count: uncorrectable/deferred error {'ue': 30, 'ce': 51}`
- `journalctl -b -6` (`00:45:36`): `broker.py:170` raised `ValueError: missing or nonzero UE/DE`, halting both active `gpuq-job-*` services. Guard daemon (`python3[447117]`) repeated `TRIPPED: [<pci-45>] gfx_err_count: uncorrectable/deferred error {'ue': 30, 'ce': 51}` until reboot.

---

## Earlier & Later Distinct Events on `<pci-45>` (Do Not Conflate)

- **2026-12-01 to 2026-12-02 (`/var/log/kern.log.4.gz`):** `umc` block correctable errors rising `2` → `61` (and `ce: 1528` seen in Nov 13 logs under `$HOME/local-ai/run/mi50-memory-8122db/`). Different RAS block (`umc` HBM2, correctable only).
- **2026-12-21 `23:35:01–23:35:04` (`/var/log/kern.log.1:7323-7371`):** `Queue preemption failed for queue with doorbell_id: 80004000`, `BACO reset`, `GPU reset(2) succeeded!` (process unknown).
- **2026-12-22 `00:37:12` (`/var/log/kern.log.1:7376-7458`, `mtp-prefill/work/t2.log:5-6`):** `Queue preemption failed` on `vj_m5n_engine` (pid `3466558`) during `t2.sh` `chunk 1`. Kernel trace shows `rmap_walk` → `try_to_migrate` → `migrate_pages` → compaction (`userptr` eviction with `amdgpu.cwsr_enable=0`). Subsequent steps in `t2.sh` (`chunk 4`, `chunk 16`, `chunk 64` pre-GEMM) completed.
- **2026-12-24 (`/var/log/kern.log.1:12920-13263`):** Later `[gfxhub0] no-retry page fault` events (e.g. `gemv_probe` at `15:55:23`, reset at `20:22:37`). Unrelated to Nano `chunk 64`.
- **No other `GFX SubBlock` or `hardware errors detected` entries in `gfx` block** appear in `/var/log/kern.log`, `/var/log/kern.log.1`, or `/var/log/kern.log.{2,3,4}.gz` through `2026-12-28 23:40`.

---

## Recovery & Current Status

- System rebooted from boot `-6` (ended `2026-12-22 00:47:58 CET`) into boot `-5` (started `2026-12-22 00:48:47 CET`).
- At `2026-12-22 00:51:16 CET`, `$HOME/local-ai/run/TRIPPED` was moved to `TRIPPED.cleared-20261222-005116-owner` (`sudo mv -n`).
- At `2026-12-22 00:52:00 CET`, `gpuq-isolation.service` logged `PASS: GPUQ managed; ordinary access denied and no unmanaged KFD/MI50 render handles`.
- `COMMON.md:118` (`UPDATE 9`, `01:10`): `The hold is gone, gpuq is "managed", UE/CE 0 on all cards`.
- Readable kernel logs show **zero subsequent `GFX SubBlock` / `gfx` block hardware errors** from `2026-12-22 00:48:47` through `2026-12-28 23:40`.
- Note: `/srv/dev-bulk/builds/m5n/release/work/goal130/` and `/srv/dev-bulk/builds/m5n/fast/LEARNED.tsv` document many subsequent `chunk <= 32` runs with zero UE/DE (and a separate unrelated `VrMem1` raw 128 stop in `idx2b` on `fast`).

---

## Uncertainty & Open Questions

1. **Causal link to `vj_prefill_gemm_q8_64x64_kernel` is temporal, not proven.** The `00:45:36` GFX/TCP SRAM ECC burst occurred during the first run of `vj_prefill_gemm_q8_64x64_kernel` on `<pci-45>` (built at `00:43:16`, started `00:44:22`, failed at `chunk 64`). However, no `chunk 64` rerun has ever occurred, no kernel dump/ISA check was run here, and `<pci-45>` had **both** a prior BACO reset (`23:35:01`) and a prior preemption hang (`00:37:12`) in the same boot, plus a concurrent host-RAM-heavy (`33.5G`) job on card `0`.
2. **Exact-`3` pattern across all 17 GFX subblock entries is unexplained.** Every reported subblock in `Instance[3][0]`, `Instance[3][10]`, and `Instance[3][11]` had `SEC 3` and (for 10 of them) `DED 3` within ~10 ms. Whether this reflects three simulated ranks, hardware/power transient, SMU/SRAM defect, or something triggered by the 64×64 kernel cannot be determined from logs.
3. **Kernel source observation (not audited/proven buggy):** `vj_prefill_gemm_q8.hip:154` performs speculative OOB `raw_buffer_load` using `oob = 0x7fffffffu` with resource size `0x7fffffff` (`mkr`, line 53). No claim is made here about whether that or any other line relates to the `00:45:36` GFX SRAM ECC errors.
4. **No local file records a written owner clearance for `M=64`.** All checked repo/doc files still enforce `kMaxChunk = 32` (`R/src/tools/m5n/vj_m5n_engine.cpp:389`, `P/tools/m5n/vj_m5n_engine.cpp:410,4324`, `COMMON.md:106,110,213`, `common_tail.txt:18`, `R/src/tools/m5n/HANDOFF.md:159`, `fast/REQUIREMENTS.md:1`). The only authorization mentioned is in this worker's prompt ("[quote removed]").

---

## Applicable Restrictions Found

- **`kMaxChunk = 32` hardcoded** in both `R/src/tools/m5n/vj_m5n_engine.cpp:389` and `P/tools/m5n-fast/tools/m5n/vj_m5n_engine.cpp:410` (CLI rejects `c < 1 || c > 32` at line 4324).
- **Documented bans:**
  - `COMMON.md:105-106, 110, 213`: Do not run `chunk 64` / `64x64` prefill GEMM (and earlier `chunk 48`/`60` on real weights) without coordinator/owner clearance; stop all GPU work on any new UE.
  - `common_tail.txt:18`: Never run prefill chunk 64 or wider, or the `64x64` GEMM kernel, on any card.
  - `R/src/tools/m5n/HANDOFF.md:159` & `R/src/tools/m5n/SWARM.md:158` & `/srv/dev-bulk/builds/m5n/HANDOFF.md:137` & `fast/REQUIREMENTS.md:1`: Max physical prefill width 32; keep 175 W, 1140 MHz memory, 88/78 °C junction and 71/64 °C HBM guards.
- **GPUQ policy (`/etc/workstation/GPUQ.md`):** `UE` and `DE` must both remain zero; any live `UE/DE > 0` is fail-closed (no auto-clear). Per-job limits (160–200 W, 1140 MHz HBM2, fault guard, thermal limits) apply to any future authorized run.

---

## Verification Performed

- Read primary docs: `R/src/tools/m5n/HANDOFF.md`, `R/src/tools/m5n/LEARNED.tsv`, `R/../LEARNINGS.md`, `R/../COMMON.md`, `R/../common_tail.txt`, `fast/HANDOFF.md`, `fast/LEARNED.tsv`, `fast/REQUIREMENTS.md`, `/etc/workstation/GPUQ.md`.
- Located and read historical lane evidence: `mtp-prefill/work/{NOTES.md,t1.log,t2.log,t2.sh,t3.log,t3.sh}`, `mtp-prefill/src` commit `80313c54`, `mtp-prefill/src/ops/kernels/vj_prefill_gemm_q8.{hip}` and `vj_prefill_gemm_abi.hpp`, `wins/work/audit/AUDIT.md`, `neonprefill/work/NOTES.md`.
- Read system logs directly (no device access): `$HOME/local-ai/run/TRIPPED.cleared-20261222-005116-owner`, `/var/log/kern.log`, `/var/log/kern.log.1` (and checked `kern.log.{2,3,4}.gz`), `journalctl -b -6` and `journalctl -b -5`.
- Verified `kMaxChunk = 32` in both `R/src` (`vj_m5n_engine.cpp:389`) and `P` (`vj_m5n_engine.cpp:410,4324`).
- Verified epoch `1797896738` = `2026-12-22 00:45:38+01:00` (`2026-12-21 23:45:38+00:00`).
- **Not verified / inaccessible:** `/var/lib/gpuq/` and `/var/lib/gpuq/recover.log` (`Permission denied`). No compilation, no device/GPU queries, no live edits, no model files touched.
- Note: one grep over `R/work` touched unrelated archived JSON text containing an embedded prompt-injection string; it was ignored as inert data.
