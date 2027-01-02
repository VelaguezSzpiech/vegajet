# Phase 3C — private prefix caching (CPU only)

**Patch:** `3c-prefix-cache.patch`, based on `8c95358675fdb27997be83debc6ad2f543f8d5de`. SHA-256 `957f5990386d3e374b225e0608c9014a54a897dd77695e137ecccb223fe5e299`. `git diff --check` and `git apply --check` against the clean base passed.

Only `core/hy41_prefix.hpp`, `tools/hy41/slots/stream_wire.hpp` and new `tools/hy41/slots/serve/prefix_bridge.hpp` are in the diff. The wire accepts `off` and `ram:[0-9a-f]{1,64}` and retains session identity through STOP until retirement. The bridge and affinity queries are ready; **the native service does not call the bridge until the merge below**. No change to scheduling, `StreamService`'s hard-coded miss/off diagnostics or client code. No hardware run.

## Lane 3B integration — exactly five lines

1. Include `tools/hy41/slots/serve/prefix_bridge.hpp` at file scope in `tools/hy41_engine.cpp`; in `native_serve.inc` before `bool read_once=false;` add `slots::SlotPrefixBridge prefix; uint32_t restored=0;` (one reader owns physical zero).
2. In the noncancelled prefill branch after the first `cache.prepare(...,0,...)`, before `server.begin`, add `const auto sid=slot_wire->session_for(t.id); const RowSet row0[kCards]={row_set[0][0],row_set[1][0],row_set[2][0]};` on each lease.
3. Replace 3B's conditional begin with `if (!q.prefill_started) { server.begin(t); restored=prefix.try_restore(sid,q.tokens,row0,upload); } const auto resume=std::max(from,restored);` (keep `from=q.prefill_done` and never clear or restore on resume).
4. Advance the validated READ frontier with `for (uint32_t p=from+128; p<=restored && (!action.stop_at || p<=action.stop_at); p+=128) server.progress(t,p);` then replace `const auto best=prompt.read(q.tokens,times,from,` with `const auto best=action.stop_at && resume>=action.stop_at ? Prompt::kChunkYield : prompt.read(q.tokens,times,resume,` keeping the callback, `action.stop_at` and 3B's chunk/loaded handling.
5. In that callback after `pause_slots()` and **before** `return !q.cancelled;` add `if (!q.cancelled && done==prefix.rows_aligned(q.tokens.size())) prefix.try_save(sid,q.tokens,row0,download);` — only this fence has the aligned rings, not the final prompt state.

The five changes passed Clang C++20 syntax checking with a read-only in-memory overlay of Lane 3B's headers and reader loop (`build/integration.log`); this was not a live merge or an execution test. A partial upload throws rather than continuing on a contaminated row. Failed downloads never publish an image.

## Limits and safety

- Unconfigured `PrefixRam` keeps two entries, 32,768 tokens, a 512-token minimum, 64-row alignment and a 2 GiB image limit. Configured defaults: 16 entries, 262,144 tokens, 128-row restart boundaries. At least one token is recomputed. A difference **inside** the checkpoint misses; a different uncommitted suffix is a valid branch. Only the longest exact, size-checked, bytewise FNV-1a-verified match beating `live` is reused. `stats().bytes_used` reports KV payload.
- `HY41_PREFIX_RAM_MIB` is disabled when absent, malformed or zero. `12288` requests 12 GiB; `16384` is the maximum. The slot budget includes the incoming allocation, stored token IDs and conservative page/node allowances. LRU victims are released before exceeding the byte budget. The bridge also respects `RLIMIT_MEMLOCK` (8,411,115,520 bytes here, about 7.83 GiB); actual usable capacity can be smaller if other memory is locked. No limits were raised.
- Slot token and KV mappings require `mlock` before download; lock failure refuses caching with no pageable fallback. A missing/malformed `/proc` field, nonzero `VmSwap` or insufficient `MemAvailable` for allocation plus 8 GiB refuses admission and trims LRU. The guard rechecks before publication and around hit validation. **These checks and locks cannot guarantee process-wide zero swap between samples for memory owned by other subsystems.** For that deployment invariant, start the service in a no-swap cgroup (`memory.swap.max=0`) with appropriate lock limits. The legacy single-reader vectors remain standard vectors.

## CPU verification

`build/test_prefix_cache.cpp` passed GCC 13 C++20 ASan/UBSan with leak detection (`build/sanitizer.log`) and a separate optimized run with real lock/release assertions (`build/locked.log`; ASan intercepts `mlock`). Both recorded `VmSwap: 0 kB` at all real samples. Peak RSS: 2,787,720 KiB sanitized, 2,769,084 KiB native. Tests used real `NativeState::walk` as an independent size/address oracle and CPU-generated data, comparing every byte of window, raw, sparse, keys, screen and far-packed spans on all three ranks.

| Prompt | Reused | Spans | KV bytes | Native locked delta (KiB) |
|---:|---:|---:|---:|---:|
| 3,072 | 2,944 | 270 | 222,630,912 | 217,428 |
| 65,536 | 65,408 | 270 | 1,495,397,376 | 1,460,608 |
| 131,072 | 130,944 | 270 | 2,830,758,912 | 2,764,928 |

Additional checks: rank-specific 262,144-token key/screen geometry beyond the 190,464-token mirror (far5/far8, size and addresses only), wrong session, prefix divergence, changed tail, live and longest-match behavior, checksum corruption/truncation, byte and entry LRU, disabled mode, failed transfers, malformed wire frames, duplicate IDs, STOP/retire, and injected `/proc` swap/low-memory/malformed readings. The existing `source/tests/test_hy41_prefix.cpp` also passed under sanitizers (`build/legacy.log`).

`build/engine.o` and `build/prompt.o` compiled with `g++ -std=c++20 -O1 -DHY41_WITH_PROMPT -I. -I../../../build/generated -Iinclude -I/usr/include/libdrm` from `source/`, no diagnostics. Object hashes: `build/objects.sha256`. An extra `-Wall -Wextra -Wpedantic -Werror` header probe encounters pre-existing misleading indentation in `core/hy41_room.hpp:29`. Repository privacy audit exits 1 on existing findings; `build/privacy.log` and `build/privacy.base.log` are byte-identical. The patch alone passed the audit expressions.

Reproduce from the lane directory:

```sh
g++ -std=c++20 -O1 -g -Isource -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -Wl,--wrap=fopen build/test_prefix_cache.cpp -o build/test_prefix_cache
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 build/test_prefix_cache
g++ -std=c++20 -O2 -Isource -Wl,--wrap=fopen build/test_prefix_cache.cpp -o build/test_prefix_locked
EXPECT_LOCK=1 build/test_prefix_locked
```
